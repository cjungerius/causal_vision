import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import convnext_base, ConvNeXt_Base_Weights


class myNN(nn.Module):
    def __init__(self, in_channels: int = 128, num_classes: int = 2):
        super(myNN, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 56x56 -> 28x28
        )

        self.layer2 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 28x28 -> 14x14
        )

        # Global Pooling
        self.layer3 = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(512, 128)
        self.fc2 = nn.Linear(128, 4)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = x.flatten(1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        return x


class myRNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 128,
        rnn_hidden_size: int = 256,
        output_size: int = 1,
        dt: float = 0.01,
        tau: float = 0.25,
    ):
        super().__init__()

        self.visual_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
        )
        
        

        self.hidden_size = rnn_hidden_size
        self.W_in = nn.Linear(512, rnn_hidden_size)
        self.W = nn.Linear(rnn_hidden_size, rnn_hidden_size)
        self.W_out = nn.Linear(rnn_hidden_size, output_size)

        self.dt = dt
        self.tau = tau
        self.alpha = self.dt / self.tau

    def init_hidden(self, batch_size, device):
        return torch.randn(batch_size, self.hidden_size, device=device)

    def encode_stimulus(self, features):
        return self.visual_encoder(features)

    def step(self, hidden, stimulus_input, noise=0.0, return_output=False):
        leaky_term = (1 - self.alpha) * hidden
        weighted_rates = self.W(F.relu(hidden))
        input_projection = self.W_in(stimulus_input)

        integration_term = self.alpha * (weighted_rates + noise + input_projection)
        hidden = leaky_term + integration_term

        if return_output:
            output = self.W_out(F.relu(hidden))
            return hidden, output
        else:
            return hidden


class myConvRNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 128,
        rnn_hidden_size: int = 256,
        dt: float = 0.01,
        tau: float = 0.25,
        task: str = "decision",
        decision_head_size: int = 256,
        output_size: int = 4,
    ):
        super().__init__()

        self.dt = dt
        self.tau = tau
        self.alpha = self.dt / self.tau
        self.task = task

        # Encoder
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, 256),
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, 512),
            nn.ReLU(),
        )

        self.hidden_channels = rnn_hidden_size

        # Recurrent conv layers
        self.W_in = nn.Conv2d(512, rnn_hidden_size, kernel_size=1)
        self.W = nn.Conv2d(rnn_hidden_size, rnn_hidden_size, kernel_size=3, padding=1)

        # Decision head
        if self.task in ["decision", "both"]:
            self.decision_head = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),  # Collapse 14x14 space to 1x1
                nn.Flatten(1),  # Shape: (Batch, rnn_hidden_size)
                nn.Linear(
                    rnn_hidden_size, decision_head_size
                ),  # Intermediate reasoning layer
                nn.ReLU(),
                nn.Linear(
                    decision_head_size, output_size
                ),  # Final output shape: (Batch, output_size)
            )

        # Decoder head — mirrors encoder, returns (B, in_channels, 56, 56)
        if self.task in ["reconstruction", "both"]:
            self.decoder = nn.Sequential(
                nn.Conv2d(rnn_hidden_size, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.ReLU(),
                nn.Upsample(
                    scale_factor=2, mode="bilinear", align_corners=False
                ),
                nn.Conv2d(512, 256, kernel_size=3, padding=1),
                nn.GroupNorm(32, 256),
                nn.ReLU(),
                nn.Upsample(
                    scale_factor=2, mode="bilinear", align_corners=False
                ),
                nn.Conv2d(256, in_channels, kernel_size=3, padding=1),
            )
            
            

    def init_hidden(self, batch_size, device):
        return torch.randn(batch_size, self.hidden_channels, 14, 14, device=device)

    def encode_stimulus(self, features):
        return self.visual_encoder(features)

    def project_input(self, stimulus_input):
        return self.W_in(stimulus_input)

    def step(self, hidden, input_projection, noise=0.0, return_output=False):
        leaky_term = (1 - self.alpha) * hidden
        weighted_rates = self.W(F.relu(hidden))

        integration_term = self.alpha * (weighted_rates + noise + input_projection)
        hidden = leaky_term + integration_term

        if return_output:
            firing_rates = F.relu(hidden)
            if self.task == "decision":
                output = self.decision_head(firing_rates)
            elif self.task == "reconstruction":
                output = self.decoder(firing_rates)
            elif self.task == "both":
                output = (self.decision_head(firing_rates), self.decoder(firing_rates))
            return hidden, output
        else:
            return hidden

    def forward(self, input_seq, noise_seq, resp_timesteps):
        """
        input_seq: (Batch, Timesteps, Channels, H, W)
        noise_seq: (Batch, Timesteps, Channels, H, W)
        """
        B, T, C, H, W = input_seq.shape
        hidden = self.init_hidden(B, input_seq.device)

        outputs = []
        for t in range(T):
            is_resp = t >= T - resp_timesteps

            if is_resp:
                # Returns TWO items
                hidden, out = self.step(
                    hidden, self.project_input(input_seq[:, t]), noise=noise_seq[:, t], return_output=True
                )
                outputs.append(out)
            else:
                # Returns ONE item
                hidden = self.step(
                    hidden, self.project_input(input_seq[:, t]), noise=noise_seq[:, t], return_output=False
                )

        # Safely stack based on the task
        if self.task == "both":
            decisions = torch.stack([o[0] for o in outputs], dim=1)
            reconstructions = torch.stack([o[1] for o in outputs], dim=1)
            return decisions, reconstructions
        else:
            return torch.stack(outputs, dim=1)


class myConvFF(nn.Module):
    """
    Feedforward (non-recurrent) counterpart to myConvRNN.

    Both stimuli are encoded with the same visual encoder as myConvRNN, the
    two encodings are concatenated along the channel dimension (stimulus 1
    first, so order is preserved), and passed through a stack of conv hidden
    layers instead of a recurrent core. The decision head and decoder are
    identical to myConvRNN's, but a single output is returned per trial
    instead of one per response timestep.

    Outputs (from forward):
        task="decision":       (B, output_size)
        task="reconstruction": (B, in_channels, 56, 56)
        task="both":           ((B, output_size), (B, in_channels, 56, 56))
    """

    def __init__(
        self,
        in_channels: int = 128,
        hidden_channels: int = 256,
        n_hidden_layers: int = 3,
        task: str = "decision",
        decision_head_size: int = 256,
        output_size: int = 4,
    ):
        super().__init__()

        self.task = task
        self.hidden_channels = hidden_channels

        # Encoder — same architecture as myConvRNN, shared across both stimuli
        # (B, in_channels, 56, 56) -> (B, 512, 14, 14)
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, 256),
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, 512),
            nn.ReLU(),
        )

        # Feedforward core replacing the recurrence
        # (B, 1024, 14, 14) -> (B, hidden_channels, 14, 14)
        layers = []
        layer_in = 2 * 512
        for _ in range(n_hidden_layers):
            layers += [
                nn.Conv2d(layer_in, hidden_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, hidden_channels),
                nn.ReLU(),
            ]
            layer_in = hidden_channels
        self.core = nn.Sequential(*layers)

        # Decision head — same as myConvRNN
        if self.task in ["decision", "both"]:
            self.decision_head = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(1),
                nn.Linear(hidden_channels, decision_head_size),
                nn.ReLU(),
                nn.Linear(decision_head_size, output_size),
            )

        # Decoder head — same as myConvRNN, returns (B, in_channels, 56, 56)
        if self.task in ["reconstruction", "both"]:
            self.decoder = nn.Sequential(
                nn.Conv2d(hidden_channels, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(512, 256, kernel_size=3, padding=1),
                nn.GroupNorm(32, 256),
                nn.ReLU(),
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(256, in_channels, kernel_size=3, padding=1),
            )

    def encode_stimulus(self, features):
        return self.visual_encoder(features)

    def forward(self, features_1, features_2):
        """
        features_1, features_2: feature-extractor outputs for stimulus 1 and 2,
        each of shape (B, in_channels, 56, 56).
        """
        x = torch.cat(
            [self.encode_stimulus(features_1), self.encode_stimulus(features_2)],
            dim=1,
        )
        h = self.core(x)

        if self.task == "decision":
            return self.decision_head(h)
        elif self.task == "reconstruction":
            return self.decoder(h)
        elif self.task == "both":
            return self.decision_head(h), self.decoder(h)


class FeatureToImageDecoder(nn.Module):
    def __init__(self, in_channels: int = 128):
        super().__init__()

        self.decoder = nn.Sequential(
            # 1. Processing layer (helps interpret the raw ConvNeXt features before expanding)
            # 56x56 -> 56x56
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 2. First Upsample: 56x56 -> 112x112
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 3. Second Upsample: 112x112 -> 224x224
            # Output channels = 3 (for R, G, B). No BatchNorm or ReLU here!
            nn.ConvTranspose2d(64, 3, kernel_size=4, stride=2, padding=1),
            # 4. Final Activation
            # Forces all pixel values strictly to [0.0, 1.0] to match original images
            nn.Sigmoid(),
        )

    def forward(self, features):
        """
        features: Tensor of shape (Batch, 128, 56, 56)
        Returns:  Tensor of shape (Batch, 3, 224, 224)
        """
        return self.decoder(features)


def get_feature_extractor(device=torch.device("cpu")):
    weights = ConvNeXt_Base_Weights.DEFAULT
    full_model = convnext_base(weights=weights)
    full_model.to(device)
    full_model.eval()

    feature_extractor = torch.nn.Sequential(*list(full_model.features.children())[:2])
    for p in feature_extractor.parameters():
        p.requires_grad = False
    return feature_extractor

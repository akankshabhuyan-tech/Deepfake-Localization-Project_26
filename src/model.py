
import copy
import torch
import torch.nn as nn
import torchvision.models as models


# ============================================================
# 1. CHANNEL ATTENTION
# ============================================================

class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):

        super().__init__()

        hidden = max(channels // reduction, 8)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_pool = torch.mean(
            x, dim=(2, 3), keepdim=True
        )

        max_pool = torch.amax(
            x, dim=(2, 3), keepdim=True
        )

        attention = (
            self.shared_mlp(avg_pool)
            + self.shared_mlp(max_pool)
        )

        attention = self.sigmoid(attention)

        return x * attention


# ============================================================
# 2. SPATIAL ATTENTION
# ============================================================

class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):

        super().__init__()

        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        avg_pool = torch.mean(
            x, dim=1, keepdim=True
        )

        max_pool = torch.amax(
            x, dim=1, keepdim=True
        )

        combined = torch.cat(
            [avg_pool, max_pool],
            dim=1
        )

        attention = self.sigmoid(
            self.conv(combined)
        )

        return x * attention


# ============================================================
# 3. CBAM
# ============================================================

class CBAM(nn.Module):

    def __init__(self, channels, reduction=16):

        super().__init__()

        self.channel_attention = ChannelAttention(
            channels, reduction
        )

        self.spatial_attention = SpatialAttention(
            kernel_size=7
        )

    def forward(self, x):

        x = self.channel_attention(x)
        x = self.spatial_attention(x)

        return x


# ============================================================
# 4. MOBILENETV2 CLASSIFIER
# ============================================================

class DeepfakeMobileNetV2(nn.Module):

    def __init__(
        self,
        backbone,
        use_cbam=False,
        num_classes=2,
        dropout=0.3
    ):

        super().__init__()

        self.use_cbam = use_cbam

        # Same MobileNetV2 backbone for both experiments.
        self.features = backbone.features

        self.num_features = backbone.last_channel

        if use_cbam:
            self.cbam = CBAM(self.num_features)
        else:
            self.cbam = nn.Identity()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.num_features, num_classes)
        )

    def forward_features(self, x):

        x = self.features(x)

        # CBAM is applied only in the attention model.
        x = self.cbam(x)

        return x

    def forward(self, x):

        x = self.forward_features(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x


# ============================================================
# 5. CREATE FAIR MODEL PAIR
# ============================================================

def create_model_pair(pretrained=True):

    print("\nInitializing MobileNetV2 models...")

    weights = None

    if pretrained:

        try:
            print("Loading ImageNet pretrained weights...")

            weights = models.MobileNet_V2_Weights.DEFAULT

            pretrained_backbone = models.mobilenet_v2(
                weights=weights
            )

            print("Pretrained weights loaded successfully.")

        except Exception as error:

            print("Pretrained weights unavailable.")
            print("Reason:", str(error))
            print("Using randomly initialized backbones.")

            pretrained_backbone = models.mobilenet_v2(
                weights=None
            )

    else:

        pretrained_backbone = models.mobilenet_v2(
            weights=None
        )

    # Both models receive identical initial backbone weights.
    baseline_backbone = copy.deepcopy(pretrained_backbone)

    attention_backbone = copy.deepcopy(pretrained_backbone)

    baseline_model = DeepfakeMobileNetV2(
        backbone=baseline_backbone,
        use_cbam=False
    )

    attention_model = DeepfakeMobileNetV2(
        backbone=attention_backbone,
        use_cbam=True
    )

    return baseline_model, attention_model


# ============================================================
# 6. MODEL INFORMATION
# ============================================================

def count_parameters(model):

    total = sum(
        p.numel() for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


if __name__ == "__main__":

    print("=" * 60)
    print("MODEL ARCHITECTURE SANITY CHECK")
    print("=" * 60)

    device = torch.device("cpu")

    baseline, attention = create_model_pair(
        pretrained=True
    )

    baseline.to(device)
    attention.to(device)

    dummy_input = torch.randn(
        2, 3, 224, 224
    ).to(device)

    baseline.eval()
    attention.eval()

    with torch.no_grad():

        baseline_output = baseline(dummy_input)

        attention_output = attention(dummy_input)

    print("\nBASELINE OUTPUT:", baseline_output.shape)
    print("CBAM OUTPUT:", attention_output.shape)

    print("\nBASELINE PARAMETERS:")
    print(count_parameters(baseline))

    print("\nCBAM PARAMETERS:")
    print(count_parameters(attention))

    print("\nFEATURE MAP SHAPE:")

    with torch.no_grad():

        feature_map = attention.forward_features(
            dummy_input
        )

    print(feature_map.shape)

    print("\nMODEL SANITY CHECK COMPLETE")

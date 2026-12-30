"""The four networks that are compared."""
import torch
from torch import nn
from torchvision import models as tv


class SmallCNN(nn.Module):
    """Baseline trained from scratch: five convolution blocks and one output layer."""

    def __init__(self, classes=3):
        super().__init__()
        layers, c = [], 3
        for out in (32, 64, 128, 192, 256):
            layers += [nn.Conv2d(c, out, 3, padding=1, bias=False), nn.BatchNorm2d(out),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c = out
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(c, classes))

    def forward(self, x):
        return self.classifier(self.features(x).mean((2, 3)))


_PRETRAINED = {
    "mobilenet_v2": (tv.mobilenet_v2, tv.MobileNet_V2_Weights.IMAGENET1K_V1),
    "efficientnet_b0": (tv.efficientnet_b0, tv.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b2": (tv.efficientnet_b2, tv.EfficientNet_B2_Weights.IMAGENET1K_V1),
}
NAMES = {"small_cnn": "Small CNN (from scratch)", "mobilenet_v2": "MobileNetV2",
         "efficientnet_b0": "EfficientNet-B0", "efficientnet_b2": "EfficientNet-B2"}


def build(name, classes=3, pretrained=True):
    if name == "small_cnn":
        return SmallCNN(classes)
    make, weights = _PRETRAINED[name]
    net = make(weights=weights if pretrained else None)
    net.classifier = nn.Sequential(nn.Dropout(0.3),
                                   nn.Linear(net.classifier[1].in_features, classes))
    return net


def freeze_statistics(net):
    """Keep the pretrained BatchNorm averages instead of re-estimating them."""
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def parameters(net):
    return sum(p.numel() for p in net.parameters())


@torch.no_grad()
def probabilities(net, x, to_input, batch=64):
    """Class probabilities for a uint8 image array."""
    net.eval()
    dev = next(net.parameters()).device
    out = [torch.softmax(net(to_input(torch.from_numpy(x[i:i + batch]).to(dev))).float(), 1).cpu()
           for i in range(0, len(x), batch)]
    return torch.cat(out).numpy()

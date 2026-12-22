"""Model definitions shared by the web app (identical to the notebook)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ByteplotCNN(nn.Module):
    """Compact CNN for greyscale byteplots: 3 blocks (32/64/128 filters), global average pooling, MLP head."""

    def __init__(self, n_classes, in_ch=1, widths=(32, 64, 128), p_drop=0.3):
        super().__init__()
        layers, c = [], in_ch
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2), nn.Dropout2d(0.1)]
            c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(p_drop), nn.Linear(c, 128), nn.ReLU(inplace=True),
                                        nn.Dropout(p_drop), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_resnet18(n_classes):
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def grad_cam(model, layer, x, cls=None):
    """Grad-CAM heat-map (0..1) for the predicted (or given) class."""
    for mod in model.modules():          # in-place ReLUs break backward hooks
        if isinstance(mod, nn.ReLU): mod.inplace = False
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval()
    x = x.clone().requires_grad_(True)
    out = model(x)
    cls = out.argmax(1).item() if cls is None else cls
    model.zero_grad()
    out[0, cls].backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().numpy(), cls

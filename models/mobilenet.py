import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

def get_mobilenet_v2(num_classes=3, pretrained=True):
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    
    # Son sınıflandırıcı katmanını güncelliyoruz
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes)
    )
    return model
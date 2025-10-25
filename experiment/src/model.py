import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
#  U-Net CAE
# ---------------------------


class Reshape(nn.Module):
    def __init__(self, *shape):
        super(Reshape, self).__init__()
        self.shape = shape

    def forward(self, x): return x.view(x.size(0), *self.shape)


class Encoder(nn.Module):
    def __init__(self, input_h, input_w, input_channels=2, latent_size=8):
        super(Encoder, self).__init__()
        self.input_h = input_h
        self.input_w = input_w
        self.dims = []
        h, w = input_h, input_w
        for i in range(5):
            self.dims.append((h, w))
            if i < 4:
                h //= 2
                w //= 2

        self.conv1 = nn.Conv2d(
            input_channels, 8, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(8, 16, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(16)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(16, 32, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(32)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Conv2d(32, 64, 3, 1, 1)
        self.bn4 = nn.BatchNorm2d(64)
        self.pool4 = nn.MaxPool2d(2, 2)

        final_h, final_w = self.dims[4]
        self.flatten = Reshape(64 * final_h * final_w)
        self.fc = nn.Linear(64 * final_h * final_w, latent_size)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x1 = self.pool1(x)
        x = F.relu(self.bn2(self.conv2(x1)))
        x2 = self.pool2(x)
        x = F.relu(self.bn3(self.conv3(x2)))
        x3 = self.pool3(x)
        x = F.relu(self.bn4(self.conv4(x3)))
        x4 = self.pool4(x)
        x4 = self.flatten(x4)
        latent = self.fc(x4)
        return latent, (x1, x2, x3, x4)


class Decoder(nn.Module):
    def __init__(self, input_h, input_w, latent_size=8, output_channels=2, skip=True):
        super(Decoder, self).__init__()
        self.dims = []
        h, w = input_h, input_w
        for i in range(5):
            self.dims.append((h, w))
            if i < 4:
                h //= 2
                w //= 2
        self.skip = skip
        skip_channels = [32, 16, 8] if skip else [0, 0, 0]
        final_h, final_w = self.dims[4]
        self.fc = nn.Linear(latent_size, 64 * final_h * final_w)
        self.unflatten = Reshape(64, final_h, final_w)
        self.bn_dec = nn.BatchNorm2d(64)

        self.upsample1 = nn.Upsample(
            size=self.dims[3], mode='bilinear', align_corners=True)
        self.deconv1 = nn.Conv2d(64 + skip_channels[0], 32, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(32)
        self.upsample2 = nn.Upsample(
            size=self.dims[2], mode='bilinear', align_corners=True)
        self.deconv2 = nn.Conv2d(32 + skip_channels[1], 16, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(16)
        self.upsample3 = nn.Upsample(
            size=self.dims[1], mode='bilinear', align_corners=True)
        self.deconv3 = nn.Conv2d(16 + skip_channels[2], 8, 3, 1, 1)
        self.bn3 = nn.BatchNorm2d(8)
        self.upsample4 = nn.Upsample(
            size=self.dims[0], mode='bilinear', align_corners=True)
        self.deconv4 = nn.Conv2d(8, output_channels, 3, 1, 1)

    def forward(self, latent, encoder_outputs):
        x1, x2, x3, x4 = encoder_outputs
        x = self.fc(latent)
        x = self.unflatten(x)
        x = F.relu(self.bn_dec(x))
        x = self.upsample1(x)
        if self.skip:
            x = torch.cat((x, x3), dim=1)
        x = F.relu(self.bn1(self.deconv1(x)))
        x = self.upsample2(x)
        if self.skip:
            x = torch.cat((x, x2), dim=1)
        x = F.relu(self.bn2(self.deconv2(x)))
        x = self.upsample3(x)
        if self.skip:
            x = torch.cat((x, x1), dim=1)
        x = F.relu(self.bn3(self.deconv3(x)))
        x = self.upsample4(x)
        x = self.deconv4(x)
        return torch.sigmoid(x)


class Autoencoder(nn.Module):
    def __init__(self, input_h, input_w, latent_size=8, input_channels=4, output_channels=None, skip=True):
        super().__init__()
        self.input_h = input_h
        self.input_w = input_w
        self.output_channels = output_channels if output_channels else input_channels
        self.encoder = Encoder(input_h=input_h, input_w=input_w,
                               input_channels=input_channels, latent_size=latent_size)
        self.decoder = Decoder(input_h=input_h, input_w=input_w,
                               latent_size=latent_size, output_channels=self.output_channels, skip=skip)

    def forward(self, x):
        latent, enc_outputs = self.encoder(x)
        out = self.decoder(latent, enc_outputs)
        return out

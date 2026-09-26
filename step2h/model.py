import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualUnit(nn.Module):
    def __init__(self, channels, kernel_size, dilation_rate):
        super(ResidualUnit, self).__init__()
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=dilation_rate*(kernel_size//2), dilation=dilation_rate)
        self.bn2 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=dilation_rate*(kernel_size//2), dilation=dilation_rate)

    def forward(self, x):
        residual = x
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        out += residual
        return out

class STEP(nn.Module):
    def __init__(self, L, W, AR):
        super(STEP, self).__init__()
        self.initial_conv = nn.Conv1d(4, L, 1)
        self.skip_conv = nn.Conv1d(L, L, 1)
        self.residual_blocks = nn.ModuleList()
        self.skip_connections = nn.ModuleList()
        self.total_dilation = 0
        self.W = W

        for i, (w, ar) in enumerate(zip(W, AR)):
            self.residual_blocks.append(ResidualUnit(L, w, ar))
            self.total_dilation += ar * (w - 1)
            if (i + 1) % 4 == 0 or (i + 1) == len(W):
                self.skip_connections.append(nn.Conv1d(L, L, 1))

        # self.crop = nn.ConstantPad1d(-self.total_dilation, 0)
        self.output_conv = nn.Conv1d(L, 1, 1)

    def forward(self, x):
        x = torch.transpose(x, 2, 1)
        x = self.initial_conv(x)
        skip = self.skip_conv(x)
        connection_idx = 0

        for i, block in enumerate(self.residual_blocks):
            x = block(x)
            if (i + 1) % 4 == 0 or (i + 1) == len(self.W):
                skip = skip + self.skip_connections[connection_idx](x)
                connection_idx += 1
        # Crop the tensor to remove padding
        skip = skip[:, :, self.total_dilation:-self.total_dilation]
        output = self.output_conv(skip)
        return output

class STEP_Multi(nn.Module):
    def __init__(self, L, W, AR):
        super(STEP_Multi, self).__init__()
        self.initial_conv = nn.Conv1d(4, L, 1)
        self.skip_conv = nn.Conv1d(L, L, 1)
        self.residual_blocks = nn.ModuleList()
        self.skip_connections = nn.ModuleList()
        self.total_dilation = 0
        self.W = W

        for i, (w, ar) in enumerate(zip(W, AR)):
            self.residual_blocks.append(ResidualUnit(L, w, ar))
            self.total_dilation += ar * (w - 1)
            if (i + 1) % 4 == 0 or (i + 1) == len(W):
                self.skip_connections.append(nn.Conv1d(L, L, 1))

        # Task-specific heads:
        # For exonic region segmentation: a single output channel (e.g., binary mask)
        self.exon_output_conv = nn.Conv1d(L, 1, 1)
        # For splice site prediction: three output channels, one per class
        self.ss_output_conv = nn.Conv1d(L, 3, 1)

    def forward(self, x):
        x = torch.transpose(x, 2, 1)
        x = self.initial_conv(x)
        skip = self.skip_conv(x)
        connection_idx = 0

        for i, block in enumerate(self.residual_blocks):
            x = block(x)
            if (i + 1) % 4 == 0 or (i + 1) == len(self.W):
                skip = skip + self.skip_connections[connection_idx](x)
                connection_idx += 1
        # Crop the tensor to remove padding
        skip = skip[:, :, self.total_dilation:-self.total_dilation]
        # Generate task-specific outputs
        exon_output = self.exon_output_conv(skip)
        ss_output = self.ss_output_conv(skip)
        return exon_output, ss_output

    def set_trainable_layers(self, n):
        """Re-configure which backbone layers are trainable.

        n=0  -> only output heads are trainable (backbone frozen).
        n>0  -> last *n* backbone layers + heads are trainable.
        n<0  -> all layers are trainable.

        Backbone layers (22 total):
          initial_conv, skip_conv, 16 residual_blocks, 4 skip_connections.
        Output heads (exon_output_conv, ss_output_conv) are always unfrozen.
        """
        # Freeze everything first
        for param in self.parameters():
            param.requires_grad = False

        # Always unfreeze output heads
        for param in self.exon_output_conv.parameters():
            param.requires_grad = True
        for param in self.ss_output_conv.parameters():
            param.requires_grad = True

        if n < 0:
            # All layers trainable
            for param in self.parameters():
                param.requires_grad = True
        elif n > 0:
            # Build ordered backbone layer list
            all_layers = []
            all_layers.append(self.initial_conv)
            all_layers.append(self.skip_conv)
            connection_idx = 0
            for i in range(len(self.residual_blocks)):
                all_layers.append(self.residual_blocks[i])
                if (i + 1) % 4 == 0 or (i + 1) == len(self.W):
                    all_layers.append(self.skip_connections[connection_idx])
                    connection_idx += 1
            # Unfreeze last n backbone layers
            for layer in all_layers[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True

class STEP_CRF(nn.Module):
    def __init__(self, L, W, AR):
        super(STEP_CRF, self).__init__()
        self.initial_conv = nn.Conv1d(4, L, 1)
        self.skip_conv = nn.Conv1d(L, L, 1)
        self.residual_blocks = nn.ModuleList()
        self.skip_connections = nn.ModuleList()
        self.total_dilation = 0
        self.W = W

        for i, (w, ar) in enumerate(zip(W, AR)):
            self.residual_blocks.append(ResidualUnit(L, w, ar))
            self.total_dilation += ar * (w - 1)
            if (i + 1) % 4 == 0 or (i + 1) == len(W):
                self.skip_connections.append(nn.Conv1d(L, L, 1))

        # self.crop = nn.ConstantPad1d(-self.total_dilation, 0)
        self.output_conv = nn.Conv1d(L, 2, 1)
        self.crf = CRF(num_tags=2, batch_first=True)

    def _forward_cnn(self, x):
        x = torch.transpose(x, 2, 1)
        x = self.initial_conv(x)
        skip = self.skip_conv(x)
        connection_idx = 0

        for i, block in enumerate(self.residual_blocks):
            x = block(x)
            if (i + 1) % 4 == 0 or (i + 1) == len(self.W):
                skip = skip + self.skip_connections[connection_idx](x)
                connection_idx += 1
        # Crop the tensor to remove padding
        skip = skip[:, :, self.total_dilation:-self.total_dilation]
        return skip

    def forward(self, x, labels=None):
        # x shape: (batch, 4, length)
        # 1) forward through your existing SpliceAI backbone
        # 2) produce raw logits with shape (batch, 2, length)
        features = self._forward_cnn(x)
        logits = self.output_conv(features)   # shape (batch, 2, length)

        # CRF library expects shape (batch, seq_len, num_tags), so permute:
        logits = logits.permute(0, 2, 1)  # => (batch, length, 2)

        if labels is not None:
            # labels shape: (batch, length) with values in {0,1}
            # negative log-likelihood
            loss = -self.crf(logits, labels)
            return loss
        else:
            # Viterbi decoding
            best_paths = self.crf.decode(logits)  # list of lists of predicted labels
            return best_paths
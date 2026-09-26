import torch
from torch.utils.data import Dataset
import h5py
from utils import one_hot_encode


class STEPEmbeddingsDataset(Dataset):
    def __init__(self, file_path):
        self.file_path = file_path
        self.sequences, self.labels = [], []
        with open(self.file_path, 'r') as file:
            while True:
                line1 = file.readline()
                line2 = file.readline()
                if not line1 or not line2:
                    break
                self.sequences.append(line1.strip())
                self.labels.append(line2.strip())

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        label = [float(char) for char in self.labels[index]]
        label = torch.tensor(label, dtype=torch.float32)
        return sequence, label

class STEPSeqTextDataset(Dataset):
    def __init__(self, file_path, binary_labels=True):
        # Load the data from the file
        self.file_path = file_path
        self.binary_labels = binary_labels
        self.sequences, self.labels = [], []
        with open(self.file_path, 'r') as file:
            while True:
                line1 = file.readline()
                line2 = file.readline()
                if not line1 or not line2:
                    break
                self.sequences.append(line1.strip())
                self.labels.append(line2.strip())

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = one_hot_encode(self.sequences[index])
        # Convert each character in the label string to a float.
        # These will be the _raw_ labels (e.g., 0, 5, 6, 7, etc.)
        raw_label = torch.tensor([float(char) for char in self.labels[index]], dtype=torch.float32)
        if self.binary_labels:
            # Convert raw labels to binary: positive (1) if label != 0, else 0.
            binary_label = (raw_label != 0).float()
            return sequence, binary_label
        else:
            return sequence, raw_label

class STEPSeqTextMultiDataset(Dataset):
    def __init__(self, file_path):
        """
        Multi-task dataset that returns RAW labels for both exon and splice site tasks.

        NEW FORMAT (4 lines per sample):
        - Line 1: Coordinates (gene mode: chr\tcenter_start\tcenter_end\tstrand\tgene_name\tgene_start\tgene_end, chromosome mode: chr\tframe_start\tframe_end) - skipped currently
        - Line 2: Sequence
        - Line 3: Exon labels
        - Line 4: Splice site labels

        Returns:
            sequence: one-hot encoded DNA sequence [4, L]
            exon_labels: raw exon labels (0, 5, 6, 7, etc.) [L]
            ss_labels: raw splice site labels (0=neither, 1=acceptor, 2=donor) [L]

        Note: Consumers (train/evaluate) should convert labels as needed for their loss functions.
        """
        self.file_path = file_path
        self.sequences, self.exon_labels, self.ss_labels = [], [], []
        with open(self.file_path, 'r') as file:
            while True:
                coords = file.readline()  # Read coordinates line (skipped for training)
                line1 = file.readline()
                line2 = file.readline()
                line3 = file.readline()
                if not coords or not line1 or not line2 or not line3:
                    break
                self.sequences.append(line1.strip())
                self.exon_labels.append(line2.strip())
                self.ss_labels.append(line3.strip())

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = one_hot_encode(self.sequences[index])
        # Return RAW labels - let the consumer decide how to use them
        exon_label = torch.tensor([float(char) for char in self.exon_labels[index]], dtype=torch.float32)
        ss_label = torch.tensor([float(char) for char in self.ss_labels[index]], dtype=torch.float32)
        return sequence, exon_label, ss_label
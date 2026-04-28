import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("fasta_output.csv")   # your CSV
# Add labels manually or from another file
# Example: df["label"] = ...

# For demo (replace this!)
df["label"] = ["class1"] * len(df)

# =========================
# 2. Encode DNA (A,C,G,T)
# =========================
mapping = {'A':1, 'C':2, 'G':3, 'T':4}

def encode(seq, max_len=100):
    seq = seq[:max_len]
    return [mapping.get(s, 0) for s in seq] + [0]*(max_len-len(seq))

X = [encode(s) for s in df["sequence"]]

# Encode labels
le = LabelEncoder()
y = le.fit_transform(df["label"])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# =========================
# 3. Dataset Class
# =========================
class DNADataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(DNADataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader  = DataLoader(DNADataset(X_test, y_test), batch_size=32)

# =========================
# 4. Simple LSTM Model
# =========================
class SimpleDNA(nn.Module):
    def __init__(self, vocab_size=5, embed_dim=32, hidden=64, num_classes=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = self.embed(x)
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

model = SimpleDNA(num_classes=len(set(y)))

# =========================
# 5. Training Setup
# =========================
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# =========================
# 6. Training Loop
# =========================
for epoch in range(5):
    model.train()
    total_loss = 0

    for x, y in train_loader:
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# =========================
# 7. Testing
# =========================
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for x, y in test_loader:
        out = model(x)
        preds = out.argmax(1)
        correct += (preds == y).sum().item()
        total += y.size(0)

print("Accuracy:", correct/total)
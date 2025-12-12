import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.datasets import fetch_california_housing

import torch
import torch.nn as nn
import torch.utils.data as Data
import matplotlib.pyplot as plt
from typing import List


# ============================================================
# 1. 数据加载与预处理
# ============================================================
housedata = fetch_california_housing(data_home="./datasets/mldata",
                                     download_if_missing=True)

X_train, X_test, y_train, y_test = train_test_split(
    housedata.data,
    housedata.target,
    test_size=0.3,
    random_state=42
)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


# ============================================================
# 2. GPU Tensor 转换
# ============================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_xt = torch.from_numpy(X_train_s.astype(np.float32)).to(device)
train_yt = torch.from_numpy(y_train.astype(np.float32)).to(device)

test_xt = torch.from_numpy(X_test_s.astype(np.float32)).to(device)
test_yt = torch.from_numpy(y_test.astype(np.float32)).to(device)

train_dataset = Data.TensorDataset(train_xt, train_yt)
train_loader = Data.DataLoader(dataset=train_dataset,
                               batch_size=1000,
                               shuffle=True,
                               num_workers=0)


# ============================================================
# 3. VSAPM 模型（仅名称变化）
# ============================================================
class VSAPM(nn.Module):
    def __init__(
        self,
        num_concepts: int,
        ranks: List[int] = None,
        dropout: float = 0,
        orthogonal: bool = False,
        ignore_unary: bool = False,
        use_geometric_mean: bool = True,
        ) -> None:
        super(VSAPM, self).__init__()

        self._num_concepts = num_concepts
        self._num_features = num_concepts
        self._ranks = ranks
        self._degree = len(ranks) + 1
        self._orthogonal = orthogonal
        self._ignore_unary = ignore_unary
        self._use_geometric_mean = use_geometric_mean

        print(f"Learning polynomial of degree {self._degree}")

        self.poly_weights = nn.ModuleList()
        self._degrees = []

        for i, _rank in enumerate(self._ranks):
            if _rank > 0:
                layer = nn.Linear(self._num_concepts, _rank, bias=False)
                if self._orthogonal:
                    layer = nn.utils.parametrizations.orthogonal(layer)
                self.poly_weights.append(layer)
                self._num_features += _rank
                self._degrees.append(i + 2)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self._num_features, 1)

    def forward(self, input):
        x = None if self._ignore_unary else input

        for i, layer in enumerate(self.poly_weights):
            _input = input
            if self._use_geometric_mean:
                _input = torch.sign(input) * torch.pow(torch.abs(input), 1 / self._degrees[i])
            xp = torch.pow(layer(_input), self._degrees[i])
            x = xp if x is None else torch.cat([x, xp], dim=-1)

        x = self.dropout(x)
        return self.classifier(x)


# ============================================================
# 4. 训练准备
# ============================================================
model = VSAPM(8, [600, 400], 0.01).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_func = nn.MSELoss()

train_loss_all = []


# ============================================================
# 5. 模型训练
# ============================================================
for epoch in range(10):
    epoch_loss = 0
    total_samples = 0

    for batch_x, batch_y in train_loader:
        pred = model(batch_x).view(-1)
        loss = loss_func(pred, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * batch_x.size(0)
        total_samples += batch_x.size(0)

    mean_loss = epoch_loss / total_samples
    train_loss_all.append(mean_loss)
    print(f"Epoch {epoch+1}, Loss: {mean_loss:.6f}")


# ============================================================
# 6. 绘制训练曲线import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.datasets import fetch_california_housing

import torch
import torch.nn as nn
import torch.utils.data as Data
import matplotlib.pyplot as plt
from typing import List


# ============================================================
# 1. 数据加载与预处理
# ============================================================
housedata = fetch_california_housing(data_home="./datasets/mldata",
                                     download_if_missing=True)

X_train, X_test, y_train, y_test = train_test_split(
    housedata.data,
    housedata.target,
    test_size=0.3,
    random_state=42
)

# 数据标准化
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)


# ============================================================
# 2. GPU Tensor 转换
# ============================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_xt = torch.from_numpy(X_train_s.astype(np.float32)).to(device)
train_yt = torch.from_numpy(y_train.astype(np.float32)).to(device)

test_xt = torch.from_numpy(X_test_s.astype(np.float32)).to(device)
test_yt = torch.from_numpy(y_test.astype(np.float32)).to(device)

train_dataset = Data.TensorDataset(train_xt, train_yt)
train_loader = Data.DataLoader(dataset=train_dataset,
                               batch_size=1000,
                               shuffle=True,
                               num_workers=0)


# ============================================================
# 3. VSAPM 模型（仅名称变化）
# ============================================================
class VSAPM(nn.Module):
    def __init__(
        self,
        num_concepts: int,
        ranks: List[int] = None,
        dropout: float = 0,
        orthogonal: bool = False,
        ignore_unary: bool = False,
        use_geometric_mean: bool = True,
        ) -> None:
        super(VSAPM, self).__init__()

        self._num_concepts = num_concepts
        self._num_features = num_concepts
        self._ranks = ranks
        self._degree = len(ranks) + 1
        self._orthogonal = orthogonal
        self._ignore_unary = ignore_unary
        self._use_geometric_mean = use_geometric_mean

        print(f"Learning polynomial of degree {self._degree}")

        self.poly_weights = nn.ModuleList()
        self._degrees = []

        for i, _rank in enumerate(self._ranks):
            if _rank > 0:
                layer = nn.Linear(self._num_concepts, _rank, bias=False)
                if self._orthogonal:
                    layer = nn.utils.parametrizations.orthogonal(layer)
                self.poly_weights.append(layer)
                self._num_features += _rank
                self._degrees.append(i + 2)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self._num_features, 1)

    def forward(self, input):
        x = None if self._ignore_unary else input

        for i, layer in enumerate(self.poly_weights):
            _input = input
            if self._use_geometric_mean:
                _input = torch.sign(input) * torch.pow(torch.abs(input), 1 / self._degrees[i])
            xp = torch.pow(layer(_input), self._degrees[i])
            x = xp if x is None else torch.cat([x, xp], dim=-1)

        x = self.dropout(x)
        return self.classifier(x)


# ============================================================
# 4. 训练准备
# ============================================================
model = VSAPM(8, [600, 400], 0.01).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
loss_func = nn.MSELoss()

train_loss_all = []


# ============================================================
# 5. 模型训练
# ============================================================
for epoch in range(10):
    epoch_loss = 0
    total_samples = 0

    for batch_x, batch_y in train_loader:
        pred = model(batch_x).view(-1)
        loss = loss_func(pred, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * batch_x.size(0)
        total_samples += batch_x.size(0)

    mean_loss = epoch_loss / total_samples
    train_loss_all.append(mean_loss)
    print(f"Epoch {epoch+1}, Loss: {mean_loss:.6f}")


# ============================================================
# 6. 绘制训练曲线
# ============================================================
plt.figure(figsize=(10, 6))
plt.plot(train_loss_all, "bo-", label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.legend()
plt.show()


# ============================================================
# 7. 测试与可视化
# ============================================================
with torch.no_grad():
    pred_y = model(test_xt).cpu().numpy().flatten()

mae = mean_absolute_error(y_test, pred_y)
print("MAE:", mae)

# 预测 vs 真实对比
idx = np.argsort(y_test)

plt.figure(figsize=(24, 10))
plt.plot(np.arange(len(y_test)), y_test[idx], c="orange", linewidth=5, label="True")
plt.scatter(np.arange(len(pred_y)), pred_y[idx], s=12, c="gray", label="Pred")
plt.xlabel("Index")
plt.ylabel("Value")
plt.grid()
plt.legend()
plt.show()

# ============================================================
plt.figure(figsize=(10, 6))
plt.plot(train_loss_all, "bo-", label="Train Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid()
plt.legend()
plt.show()


# ============================================================
# 7. 测试与可视化
# ============================================================
with torch.no_grad():
    pred_y = model(test_xt).cpu().numpy().flatten()

mae = mean_absolute_error(y_test, pred_y)
print("MAE:", mae)

# 预测 vs 真实对比
idx = np.argsort(y_test)

plt.figure(figsize=(24, 10))
plt.plot(np.arange(len(y_test)), y_test[idx], c="orange", linewidth=5, label="True")
plt.scatter(np.arange(len(pred_y)), pred_y[idx], s=12, c="gray", label="Pred")
plt.xlabel("Index")
plt.ylabel("Value")
plt.grid()
plt.legend()
plt.show()

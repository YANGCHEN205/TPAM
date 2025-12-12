#矩阵输入test
from typing import List
import math
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from visdom import Visdom
import datetime
import logging
import os
import openpyxl as op    
from openpyxl import load_workbook 
import numpy 
import Fig_loss


# =============================================================
# Excel 写入
# =============================================================
def op_toExcel(epoch, train_loss, val_loss, val_acc, path):
    out_path = path + '/outdata.xlsx'
    if epoch == 0:
        wb = op.Workbook()
        ws = wb['Sheet']
        ws.append(['epoch', 'train_loss', 'val_loss', 'val_acc'])
        ws.append([epoch, train_loss, val_loss, val_acc])
        wb.save(out_path)
    else:
        wb = load_workbook(out_path)
        ws = wb['Sheet']
        ws.append([epoch, train_loss, val_loss, val_acc])
        wb.save(out_path)


# =============================================================
# 日志记录
# =============================================================
def get_logger(log_path, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(log_path, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


# =============================================================
# 模型保存 / 加载
# =============================================================
def save_model(save_path, epoch, optimizer, model, scheduler,
               train_loss, val_loss, val_acc, max_val_acc=False):

    save_flag = False

    if max_val_acc:
        save_path = save_path + 'max_val_acc' + '.pth'
        save_flag = True
    else:
        if epoch % 20 == 0:
            save_path = save_path + str(epoch) + '.pth'
            save_flag = True

    if save_flag:
        torch.save({
            'epoch': epoch,
            'optimizer_dict': optimizer.state_dict(),
            'model_dict': model.state_dict(),
            'scheduler': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_acc': val_acc
        }, save_path)
        print("model save success")


# =============================================================
# Matrix_multi（保持逻辑不变）
# =============================================================
class Matrix_multi(nn.Module):
    def __init__(self, input_div1, input_div2, output, bias=True):
        super(Matrix_multi, self).__init__()
        self.weight_div1 = nn.Parameter(torch.empty(input_div1, output))
        self.weight_div2 = nn.Parameter(torch.empty(input_div2, output))

        nn.init.kaiming_uniform_(self.weight_div1)
        nn.init.kaiming_uniform_(self.weight_div2)

        if bias:
            self.bias = nn.Parameter(torch.randn(output))
        else:
            self.bias = nn.Parameter(torch.zeros(output), requires_grad=False)

    def forward(self, input):
        weight = torch.einsum('ik, jk -> ijk', self.weight_div1, self.weight_div2)
        out = torch.einsum('ijk, jkl -> il', input, weight.data)
        return out


# =============================================================
# ★ MSPAM ————（仅改名字，结构不变）
# =============================================================
class MSPAM(nn.Module):
    def __init__(
        self,
        matrix_div1: int,
        matrix_div2: int,
        ranks: List[int] = None,
        dropout: float = 0,
        orthogonal: bool = False,
        ignore_unary: bool = False,
        use_geometric_mean: bool = True,
    ) -> None:

        super(MSPAM, self).__init__()
        self._matrix_div1 = matrix_div1
        self._matrix_div2 = matrix_div2
        self._num_features = 0
        self._ranks = ranks
        self._degree = len(ranks) + 1
        self._orthogonal = orthogonal
        self._ignore_unary = ignore_unary
        self._use_geometric_mean = use_geometric_mean

        print(f"Learning polynomial of degree {self._degree}")

        self.poly_weights = nn.ModuleList()
        self._degrees = []

        self._ranks.insert(0, 1)  # unary term

        for i, rnk in enumerate(self._ranks):
            layer = Matrix_multi(self._matrix_div1, self._matrix_div2, rnk, bias=False)
            if self._orthogonal:
                layer = nn.utils.parametrizations.orthogonal(layer)

            self.poly_weights.append(layer)
            self._num_features += rnk
            self._degrees.append(i + 1)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self._num_features, 10)

    def forward(self, input):

        x = None

        for i, layer in enumerate(self.poly_weights):
            _input = input
            if self._use_geometric_mean:
                _input = torch.sign(input) * torch.pow(torch.abs(input), 1 / self._degrees[i])

            xp = torch.pow(layer(_input), self._degrees[i])

            if i == 0:
                x = xp
            else:
                x = torch.cat([x, xp], dim=-1)

        x = self.dropout(x)
        return self.classifier(x)


# =============================================================
# 数据加载和训练流程（保持不变）
# =============================================================

batch_size = 200

train_db = datasets.MNIST('../data', train=True, download=True,
                          transform=transforms.ToTensor())
train_loader = torch.utils.data.DataLoader(train_db, batch_size=batch_size, shuffle=True)

test_db = datasets.MNIST('../data', train=False, transform=transforms.ToTensor())
test_loader = torch.utils.data.DataLoader(test_db, batch_size=batch_size, shuffle=True)

print('train:', len(train_db), 'test:', len(test_db))

train_db, val_db = torch.utils.data.random_split(train_db, [50000, 10000])
train_loader = torch.utils.data.DataLoader(train_db, batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_db, batch_size=batch_size, shuffle=True)


# =============== Init Path ===============
epochs = 3
current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M")
os_path = './矩阵/模型参数/Matrix-inputmspam-minist/' + current_time
os.makedirs(os_path, exist_ok=True)
path = os_path + '/model_parameters_'
log_path = os_path + '/Matrix-inputmspam-minist-info.log'

device = torch.device('cuda:0')

# ★ 将 SPAM 改为 MSPAM
model = MSPAM(28, 28, [2000, 4000], 0).cuda(device)
print(model)

optimizer = torch.optim.NAdam(model.parameters(), lr=0.08, weight_decay=9.783e-10)
criteon = nn.CrossEntropyLoss().to(device)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)

logger = get_logger(log_path)
temp_val_acc = 0

# =============================================================
# 训练
# =============================================================
for epoch in range(epochs):

    train_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.view(-1, 28, 28).to(device)
        target = target.to(device)

        logits = model(data)
        loss = criteon(logits, target)
        train_loss = loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_idx % 100 == 0:
            print(f"Train Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)}] "
                  f"Loss: {loss.item():.6f}")

    # Validation
    val_loss = 0
    val_correct = 0
    for data, target in val_loader:
        data = data.view(-1, 28, 28).to(device)
        target = target.to(device)

        logits = model(data)
        val_loss += criteon(logits, target).item()
        pred = logits.argmax(dim=1)
        val_correct += pred.eq(target).sum().cpu()

    val_loss /= len(val_loader.dataset)
    val_acc = (100. * val_correct / len(val_loader.dataset)).item()

    print(f"\nVAL set: loss={val_loss:.8f}, acc={val_acc:.2f}%\n")

    # 保存最优模型
    if val_acc > temp_val_acc:
        temp_val_acc = val_acc
        save_model(path, epoch, optimizer, model, scheduler,
                   train_loss, val_loss, val_acc, max_val_acc=True)

    scheduler.step()
    save_model(path, epoch, optimizer, model, scheduler,
               train_loss, val_loss, val_acc)

    logger.info(f"Epoch {epoch}/{epochs} train_loss={train_loss:.7f} "
                f"val_loss={val_loss:.7f} val_acc={val_acc:.2f} lr={optimizer.param_groups[0]['lr']:.6f}")

    op_toExcel(epoch, train_loss, val_loss, val_acc, os_path)

# =============================================================
# Test
# =============================================================
test_loss = 0
correct = 0

for data, target in test_loader:
    data = data.view(-1, 28, 28).to(device)
    target = target.to(device)

    logits = model(data)
    test_loss += criteon(logits, target).item()
    pred = logits.argmax(dim=1)
    correct += pred.eq(target).sum().cpu()

test_loss /= len(test_loader.dataset)

print(f"\nTest set: loss={test_loss:.8f}, acc={100. * correct / len(test_loader.dataset):.2f}%\n")

Fig_loss.fig_loss(os_path)

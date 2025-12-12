#矩阵输入test
from typing import List
import numpy as np
import math
import torch
import torch.nn as nn
from torchvision import datasets, transforms
import datetime
import logging
import os
import openpyxl as op    
from openpyxl import load_workbook 
import numpy 
import Fig_loss
from fvcore.nn import FlopCountAnalysis, parameter_count_table
import matplotlib.pyplot as plt

#Excel：表格的基本组成：workbook -> sheet -> cell -> cell(行列号定位cell)
def op_toExcel(epoch,train_loss,val_loss,val_acc,path):  # openpyxl库储存数据到excel
    
    out_path=path+'/outdata.xlsx'
    if epoch==0:
        wb = op.Workbook() 
        ws = wb['Sheet'] 
        ws.append(['eopch','train_loss','val_loss','val_acc']) 
        d = epoch,train_loss,val_loss,val_acc
        ws.append(d)
        wb.save(out_path)
    else:
        wb = load_workbook(out_path)
        ws = wb['Sheet']
        d = epoch,train_loss,val_loss,val_acc
        ws.append(d)
        wb.save(out_path)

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

def save_model(save_path, epoch, optimizer, model,scheduler,train_loss,val_loss,val_acc,max_val_acc=False):

    save_flag=False
    if max_val_acc:
        save_path=save_path +'max_val_acc'+'.pth'
        save_flag=True
    else:
        if epoch%20==0:
            save_path=save_path + str(epoch) +'.pth'
            save_flag=True

    if save_flag:
        torch.save({'epoch': epoch,
                    'optimizer_dict': optimizer.state_dict(),
                    'model_dict': model.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'train_loss':train_loss,
                    'val_loss':val_loss,
                    'val_acc':val_acc},
                    save_path)
        print("model save success")

def load_model(save_name, optimizer, model,scheduler):
    model_data = torch.load(save_name)
    print(model_data)
    model.load_state_dict(model_data['model_dict'])
    optimizer.load_state_dict(model_data['optimizer_dict'])
    scheduler.load_state_dict(model_data['scheduler'])
    print("model load success")


def plot_loss(path,epochs):
    train_loss1_fig=plt.figure(figsize = ((8,6)))
    y = []
    np_path=path+'.npy'
    enc = np.load(np_path)
    y= list(enc)
    x=np.linspace(start = 1, stop = epochs, num = len(y))
    x=list(x)
    plt.plot(x, y, '.-')
    plt_title = 'BATCH_SIZE = 32; LEARNING_RATE:0.001'
    plt.title(plt_title)
    plt.xlabel('epoch')
    plt.ylabel('LOSS')
    file_name=path+'1.png'
    figure2 = train_loss1_fig.get_figure()    
    figure2.savefig(file_name, dpi = 400)  
    plt.show()

# -------------------------------------------------------------
#   Tensor_multi 与 SPAM 改为 T-SPAM
# -------------------------------------------------------------

class Tensor_multi(nn.Module):
    
    def __init__(self, input_div1, input_div2,input_div3, output,bias:bool=True):
        super(Tensor_multi,self).__init__()
        self.input_div1=input_div1
        self.input_div2=input_div2
        self.output=output
        self.weight_div1=nn.Parameter(torch.empty(input_div1,output),requires_grad=True)
        self.weight_div2=nn.Parameter(torch.empty(input_div2,output),requires_grad=True)
        self.weight_div3=nn.Parameter(torch.empty(input_div3,output),requires_grad=True)
        self.weight_div1=torch.nn.init.kaiming_uniform_(self.weight_div1)
        self.weight_div2=torch.nn.init.kaiming_uniform_(self.weight_div2)
        self.weight_div3=torch.nn.init.kaiming_uniform_(self.weight_div3)

    def forward(self, input):
        temp_out1=torch.einsum('hijk,il-> hjkl',input,self.weight_div1)
        temp_out2=torch.einsum('hjkl,jl-> hkl',temp_out1,self.weight_div2)
        temp_out3=torch.einsum('hkl,kl-> hl',temp_out2,self.weight_div3)
        return temp_out3


# ====== **SPAM_Tensor → T_SPAM_Tensor (全面替换类名)** ======
class T_SPAM_Tensor(nn.Module):
    def __init__(
        self,
        Tensor_div1:int,
        Tensor_div2:int,
        Tensor_div3:int,
        ranks: List[int] = None,
        dropout: float = 0,
        orthogonal: bool = False,
        ignore_unary: bool = False,
        use_geometric_mean: bool = True, 
        ) -> None:
        super(T_SPAM_Tensor, self).__init__()
        self._Tensor_div1=Tensor_div1
        self._Tensor_div2=Tensor_div2
        self._Tensor_div3=Tensor_div3
        self._num_features = 0
        self._ranks = ranks     
        self._degree = len(ranks)
        self._orthogonal = orthogonal
        self._ignore_unary = ignore_unary
        self._use_geometric_mean = use_geometric_mean

        print(f"T-SPAM Polynomial degree {self._degree}")

        self.poly_weights = nn.ModuleList()
        self._degrees = []

        for i, _rank in enumerate(self._ranks):
            if _rank > 0:
                _deg_x = Tensor_multi(self._Tensor_div1,self._Tensor_div2,self._Tensor_div3,_rank)
                if self._orthogonal:
                    _deg_x = nn.utils.parametrizations.orthogonal(_deg_x)
                self.poly_weights.append(_deg_x)
                self._num_features += _rank
                self._degrees.append(i + 1)

        if dropout > 0:
            self.dropout = nn.Dropout(dropout)
        else:
            self.dropout = nn.Identity()

        self.classifier = nn.Linear(self._num_features, 10)

    def forward(self, input):
        x = None
        if not self._ignore_unary:
            x = input
        for i, _polynomial in enumerate(self.poly_weights):
            _input = input
            if self._use_geometric_mean:
                _input = torch.sign(input) * torch.pow(
                    torch.abs(input), 1 / self._degrees[i]
                )
            _xp = torch.pow(_polynomial(_input), self._degrees[i])

            if i == 0:
                x = _xp
            else:
                x = torch.cat([x, _xp], dim=-1)

        x = self.dropout(x)
        return self.classifier(x)

#%% 数据加载 CIFAR10
batch_size=64

train_db = datasets.CIFAR10('/root/progrom/data', train=True, download=True,
                   transform=transforms.Compose([
                       transforms.ToTensor(),
                       transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                            std=[0.229, 0.224, 0.225])
                   ]))

train_loader = torch.utils.data.DataLoader(
    train_db,
    batch_size=batch_size, shuffle=True,num_workers=16,pin_memory=True)


test_db = datasets.CIFAR10('/root/progrom/data', train=False, transform=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]) 
]))
test_loader = torch.utils.data.DataLoader(test_db,
    batch_size=batch_size, shuffle=True,num_workers=16,pin_memory=True)


print('train:', len(train_db), 'test:', len(test_db))
train_db, val_db = torch.utils.data.random_split(train_db, [40000, 10000])
print('db1:', len(train_db), 'db2:', len(val_db))

train_loader = torch.utils.data.DataLoader(
    train_db,
    batch_size=batch_size, shuffle=True,num_workers=16,pin_memory=True)
val_loader = torch.utils.data.DataLoader(
    val_db,
    batch_size=batch_size, shuffle=True,num_workers=16,pin_memory=True)



rank_list=([50,700],[400,400])
Weight_de=[1e-7,1e-7]
print(len(rank_list))

#%% 训练主循环

for h in range(len(rank_list)):
    
    rank_list_apply=rank_list[h]
    device = torch.device('cuda:0')

    # ======= 使用改名后的 T_SPAM_Tensor =======
    model = T_SPAM_Tensor(3,32,32,rank_list_apply,0).cuda(device)
    model.to(device)
    
    print('Using device:', device)
    print()
    if device.type == 'cuda':
        print(torch.cuda.get_device_name(0))
    print(model)

    optimizer = torch.optim.NAdam(model.parameters(),lr=0.001,weight_decay=Weight_de[h])
    criteon = nn.CrossEntropyLoss().to(device)
    step_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.2)

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    os_path='/root/progrom/spam-test-code/三维图像/tensor_TSPAM/'+ current_time+'+rank'+str(rank_list[h])+'weight_de_'+str(Weight_de[h])
    os.makedirs(os_path, exist_ok=True)
    path=os_path+'/model_parameters_'
    log_path=os_path+'/tensor_TSPAM.log'

    param_total = sum([param.nelement() for param in model.parameters()])
    input = torch.randn(1,3,32,32).to(device)
    flops = FlopCountAnalysis(model, input)
    logger = get_logger(log_path)

    logger.info('Degree:[{}]\t Ranks:{}\t Dropout:[0.2]\t param_total:[{}M]\t flops:[{}M]\t model.parameter:[{}]\n'.format(
        (len(rank_list_apply)),(rank_list_apply),(param_total/1e6),(flops.total()/1e6),parameter_count_table(model)))
    
    epochs=61
    temp_val_acc=0
    fig_path=os_path+'/train_loss'
    Loss=[] 

    for epoch in range(epochs):       
        train_loss = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.cuda()
            logits = model(data)
            loss = criteon(logits, target)
            train_loss=loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
                
            if batch_idx % 100== 0:
                Loss.append(train_loss)
                print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    epoch, batch_idx * len(data), len(train_loader.dataset),
                        100. * batch_idx / len(train_loader), loss.item()))

        Loss0 = np.array(Loss)
        np.save(fig_path,Loss)

        val_loss = 0
        val_correct = 0
        for data, target in val_loader:
            data, target = data.to(device), target.cuda()
            logits = model(data)
            val_loss += criteon(logits, target).item()
            pred = logits.data.max(1)[1]
            val_correct += pred.eq(target.data).sum().cpu()

        val_loss /= len(val_loader.dataset)
        val_acc=(100. * val_correct / len(val_loader.dataset)).item()

        print('\n VAL set: Average loss: {:.8f}, Accuracy: {}/{} ({:.2f}%)\n'.format(
            val_loss, val_correct, len(val_loader.dataset),val_acc))
        
        if val_acc>temp_val_acc:
            temp_val_acc=val_acc
            save_model(path,epoch,optimizer,model,step_scheduler,train_loss,val_loss,val_acc,max_val_acc=True)

        step_scheduler.step() 

        print("当前lr为{}".format(optimizer.param_groups[0]['lr'])) 
        save_model(path,epoch,optimizer,model,step_scheduler,train_loss,val_loss,val_acc)
        
        logger.info('Epoch:[{}/{}]\t train_loss={:.7f}\t val_loss={:.7f}\t val_acc={:.2f}\t learning_rate{:.6f}'.format(
            epoch ,epochs, train_loss, val_loss,val_acc,optimizer.param_groups[0]['lr']))
        op_toExcel(epoch,train_loss,val_loss,val_acc,os_path)

    test_loss = 0
    correct = 0

    for data, target in test_loader:
        data, target = data.to(device), target.cuda().to(torch.int64)
        logits = model(data)
        test_loss += criteon(logits, target).item()  
        pred = logits.data.max(1)[1]
        correct += pred.eq(target.data).sum().cpu()

    test_loss /= len(test_loader.dataset)
    print('\nTest set: Average loss: {:.8f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

    test_acc=(100. * correct / len(test_loader.dataset)).item()
    logger.info('test_loss={:.7f}\t  test_acc={:.2f}\t'.format(test_loss, test_acc))

    Fig_loss.fig_loss(os_path)
    plot_loss(fig_path,epochs)

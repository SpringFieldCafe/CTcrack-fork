from __future__ import division
import copy
import os
import time
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
from utils.utils import *
from pathlib import Path
from newloader import Crack_loader
from model.TransMUNet import TransMUNet
from torch.utils.data import DataLoader
from ptflops import get_model_complexity_info
os.environ["CUDA_VISIBLE_DEVICES"] = "0"


SCRIPT_NAME = 'train_crack.py'
BAR_FORMAT = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'

setup_seed(42)
number_classes = int(config['number_classes'])
input_channels = 3
best_val_loss = np.inf
best = 0
device = 'cuda' if torch.cuda.is_available() else 'cpu'
progress_refresh = get_progress_refresh_seconds()
train_colour = get_config_value('progress_train_colour', 'green')
val_colour = get_config_value('progress_val_colour', 'cyan')
use_amp = bool(int(get_config_value('use_amp', 1))) and device == 'cuda'
if bool(int(get_config_value('use_cudnn_benchmark', 1))) and device == 'cuda':
    torch.backends.cudnn.benchmark = True

os.makedirs('./checkpoints', exist_ok=True)

data_tra_path = config['path_to_tradata']
data_val_path = config['path_to_valdata']

DIR_IMG_tra  = os.path.join(data_tra_path, 'images')
DIR_MASK_tra = os.path.join(data_tra_path, 'masks')

DIR_IMG_val  = os.path.join(data_val_path, 'images')
DIR_MASK_val = os.path.join(data_val_path, 'masks')

img_names_tra  = [path.name for path in Path(DIR_IMG_tra).glob('*.jpg')]
mask_names_tra = [path.name for path in Path(DIR_MASK_tra).glob('*.png')]

img_names_val  = [path.name for path in Path(DIR_IMG_val).glob('*.jpg')]
mask_names_val = [path.name for path in Path(DIR_MASK_val).glob('*.png')]

train_dataset = Crack_loader(img_dir=DIR_IMG_tra, img_fnames=img_names_tra, mask_dir=DIR_MASK_tra, mask_fnames=mask_names_tra, isTrain=True)
valid_dataset = Crack_loader(img_dir=DIR_IMG_val, img_fnames=img_names_val, mask_dir=DIR_MASK_val, mask_fnames=mask_names_val, resize=True)
print(f'train_dataset:{len(train_dataset)}')
print(f'valiant_dataset:{len(valid_dataset)}')

train_loader  = DataLoader(train_dataset, batch_size = int(config['batch_size_tr']), shuffle= True,  drop_last=True)
val_loader    = DataLoader(valid_dataset, batch_size = int(config['batch_size_va']), shuffle= False, drop_last=True)

write_audit_event(
    script=SCRIPT_NAME,
    phase='setup',
    event='run_start',
    total_steps=len(train_loader) + len(val_loader),
    percent=0,
)

Net = TransMUNet(n_classes = number_classes)
flops, params = get_model_complexity_info(Net, (3, 256, 256), as_strings=True, print_per_layer_stat=False)
print('flops: ', flops, 'params: ', params)
message = 'flops:%s, params:%s' % (flops, params)

Net = Net.to(device)
# load pretrained model
if int(config['pretrained']):
    Net.load_state_dict(torch.load(config['saved_model'], map_location='cpu')['model_weights'])
    best_val_loss = torch.load(config['saved_model'], map_location='cpu')['val_loss']

optimizer = optim.Adam(Net.parameters(), lr= float(config['lr']))
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor = 0.5, patience = config['patience'])
criteria  = DiceBCELoss()
scaler = GradScaler(enabled=use_amp)

# visual
visualizer = Visualizer(isTrain=True)
log_name = os.path.join('./checkpoints', config['loss_filename'])
with open(log_name, "a") as log_file:
    log_file.write('%s\n' % message)
    log_file.write('use_amp:%s, cudnn_benchmark:%s\n' % (use_amp, torch.backends.cudnn.benchmark))
    log_file.flush()


for ep in range(int(config['epochs'])):
    epoch_number = ep + 1
    epoch_started = time.time()
    lr = optimizer.state_dict()['param_groups'][0]['lr']
    write_audit_event(
        script=SCRIPT_NAME,
        phase='epoch',
        event='epoch_start',
        epoch=epoch_number,
        step=0,
        total_steps=len(train_loader) + len(val_loader),
        percent=0,
        lr=lr,
    )

    # train
    Net.train()
    epoch_loss = 0
    train_started = time.time()
    last_train_audit = train_started
    train_bar = tqdm(
        train_loader,
        desc='Epoch %d/%d train' % (epoch_number, int(config['epochs'])),
        mininterval=progress_refresh,
        colour=train_colour,
        bar_format=BAR_FORMAT,
        dynamic_ncols=True,
    )
    for itter, batch in enumerate(train_bar):
        img = batch['image'].to(device, dtype=torch.float)
        msk = batch['mask'].to(device)
        boundary = batch['boundary'].to(device)
        mask_type = torch.float32 if Net.n_classes == 1 else torch.long
        msk = msk.to(device=device, dtype=mask_type)
        boundary = boundary.to(device=device, dtype=mask_type)
        with autocast(enabled=use_amp):
            msk_pred, B = Net(img, istrain=True)
        loss = criteria(msk_pred.float(), msk)
        loss_boundary = criteria(B.float(), boundary)
        tloss = (0.8*(loss)) + (0.2*loss_boundary)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(tloss).backward()
        epoch_loss += tloss.detach().item()
        scaler.step(optimizer)
        scaler.update()

        step = itter + 1
        mean_train_loss = epoch_loss / step
        lr = optimizer.state_dict()['param_groups'][0]['lr']
        elapsed = time.time() - train_started
        eta = estimate_eta_seconds(elapsed, step, len(train_loader))
        percent = 100 * step / len(train_loader) if len(train_loader) else 100
        train_bar.set_postfix(loss='%.6f' % mean_train_loss, lr='%.6g' % lr, pct='%.1f%%' % percent)

        now = time.time()
        if now - last_train_audit >= progress_refresh or step == len(train_loader):
            write_audit_event(
                script=SCRIPT_NAME,
                phase='train',
                event='train_progress' if step < len(train_loader) else 'train_end',
                epoch=epoch_number,
                step=step,
                total_steps=len(train_loader),
                percent=percent,
                loss=mean_train_loss,
                lr=lr,
                elapsed_sec=elapsed,
                eta_sec=eta,
            )
            last_train_audit = now

    visualizer.print_current_losses(epoch=epoch_number, iters=len(train_loader), loss=mean_train_loss, lr=lr, isVal=False)

    # eval
    with torch.no_grad():
        print('val_mode')
        val_loss = 0
        Net.eval()
        val_started = time.time()
        last_val_audit = val_started
        val_bar = tqdm(
            val_loader,
            desc='Epoch %d/%d val' % (epoch_number, int(config['epochs'])),
            mininterval=progress_refresh,
            colour=val_colour,
            bar_format=BAR_FORMAT,
            dynamic_ncols=True,
        )
        for itter, batch in enumerate(val_bar):
            img = batch['image'].to(device, dtype=torch.float)
            msk = batch['mask'].to(device)
            mask_type = torch.float32 if Net.n_classes == 1 else torch.long
            msk = msk.to(device=device, dtype=mask_type)
            with autocast(enabled=use_amp):
                msk_pred = Net(img)
            loss = criteria(msk_pred.float(), msk)
            val_loss += loss.item()

            step = itter + 1
            mean_val_loss = val_loss / step
            elapsed = time.time() - val_started
            eta = estimate_eta_seconds(elapsed, step, len(val_loader))
            percent = 100 * step / len(val_loader) if len(val_loader) else 100
            val_bar.set_postfix(val_loss='%.6f' % mean_val_loss, pct='%.1f%%' % percent)

            now = time.time()
            if now - last_val_audit >= progress_refresh or step == len(val_loader):
                write_audit_event(
                    script=SCRIPT_NAME,
                    phase='val',
                    event='val_progress' if step < len(val_loader) else 'val_end',
                    epoch=epoch_number,
                    step=step,
                    total_steps=len(val_loader),
                    percent=percent,
                    val_loss=mean_val_loss,
                    lr=lr,
                    elapsed_sec=elapsed,
                    eta_sec=eta,
                )
                last_val_audit = now

        visualizer.print_current_losses(epoch=epoch_number, loss=abs(mean_val_loss), isVal=True)
        # Check the performance and save the model
        if mean_val_loss < best_val_loss:
            best = epoch_number
            best_val_loss = copy.deepcopy(mean_val_loss)
            print('New best loss, saving...,best_val_loss=%6f' % (best_val_loss))
            with open(log_name, "a") as log_file:
                message = 'New best loss, saving...,best_val_loss=%6f' % (best_val_loss)
                log_file.write('%s\n' % message)
                log_file.flush()
            write_audit_event(
                script=SCRIPT_NAME,
                phase='checkpoint',
                event='best_model_saved',
                epoch=epoch_number,
                step=len(val_loader),
                total_steps=len(val_loader),
                percent=100,
                val_loss=best_val_loss,
                lr=lr,
                elapsed_sec=time.time() - epoch_started,
                eta_sec=0,
            )
            state = copy.deepcopy({'model_weights': Net.state_dict(), 'val_loss': best_val_loss})
            torch.save(state, config['saved_model'])

    scheduler.step(mean_val_loss)

    if epoch_number == int(config['epochs']):
        visualizer.print_end(best, best_val_loss)
        state = copy.deepcopy({'model_weights': Net.state_dict(), 'val_loss': best_val_loss})
        torch.save(state, config['saved_model_final'])
        write_audit_event(
            script=SCRIPT_NAME,
            phase='checkpoint',
            event='final_model_saved',
            epoch=epoch_number,
            step=len(train_loader) + len(val_loader),
            total_steps=len(train_loader) + len(val_loader),
            percent=100,
            val_loss=best_val_loss,
            lr=lr,
            elapsed_sec=time.time() - epoch_started,
            eta_sec=0,
        )

write_audit_event(
    script=SCRIPT_NAME,
    phase='train',
    event='run_end',
    step=int(config['epochs']),
    total_steps=int(config['epochs']),
    percent=100,
    val_loss=best_val_loss,
    lr=optimizer.state_dict()['param_groups'][0]['lr'],
    eta_sec=0,
)
print('Trainng phase finished')



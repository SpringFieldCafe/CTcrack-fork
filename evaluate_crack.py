import time
import argparse
import codecs
import csv
from tqdm import tqdm
from newloader import *
from pathlib import Path
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from model.TransMUNet import TransMUNet
from utils.utils import (
    config,
    estimate_eta_seconds,
    get_config_value,
    get_img_patches,
    get_progress_refresh_seconds,
    merge_pred_patches,
    write_audit_event,
)


SCRIPT_NAME = 'evaluate_crack.py'
BAR_FORMAT = '{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=str, default='./results.prf')
parser.add_argument('--metrics_output', type=str, default='./outputs/eval_metrics/eval_threshold_metrics.csv')
parser.add_argument('--thresh_step', type=float, default=0.01)
args = parser.parse_args()


def cal_prf_metrics(pred_list, gt_list, thresh_step=0.01):
    final_accuracy_all = []

    for thresh in np.arange(0.0, 1.0, thresh_step):
        statistics = []
        
        for pred, gt in zip(pred_list, gt_list):
            gt_img   = (gt).astype('uint8')
            pred_img = (pred > thresh).astype('uint8')
            # calculate each image
            statistics.append(get_statistics(pred_img, gt_img))
        
        # get tp, fp, tn, fn
        tp = np.sum([v[0] for v in statistics])
        fp = np.sum([v[1] for v in statistics])
        tn = np.sum([v[2] for v in statistics])
        fn = np.sum([v[3] for v in statistics])

        # calculate precision
        p_acc = 1.0 if tp==0 and fp==0 else tp/(tp+fp)
        # calculate recall
        r_acc = 0.0 if tp==0 and fn==0 else tp/(tp+fn)
        # calculate false positive rate
        fpr = 0.0 if fp==0 and tn==0 else fp/(fp+tn)
        # calculate f-score and IoU
        f1 = 0.0 if p_acc==0 and r_acc==0 else 2*p_acc*r_acc/(p_acc+r_acc)
        iou = 0.0 if tp==0 and fp==0 and fn==0 else tp/(tp+fp+fn)
        final_accuracy_all.append([thresh, p_acc, r_acc, f1, tp, fp, tn, fn, fpr, r_acc, iou])
    return final_accuracy_all


def get_statistics(pred, gt):
    """
    return tp, fp, tn, fn
    """
    tp = np.sum((pred==1)&(gt==1))
    fp = np.sum((pred==1)&(gt==0))
    tn = np.sum((pred==0)&(gt==0))
    fn = np.sum((pred==0)&(gt==1))
    return [tp, fp, tn, fn]


def save_results(input_list, output_path):
    with codecs.open(output_path, 'w', encoding='utf-8') as fout:
        for ll in input_list:
            line = '\t'.join(['%.4f'%v for v in ll[:4]])+'\n'
            fout.write(line)


def save_detailed_results(input_list, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'threshold', 'precision', 'recall', 'f1',
        'tp', 'fp', 'tn', 'fn', 'fpr', 'tpr', 'iou'
    ]
    with output_path.open('w', newline='', encoding='utf-8') as fout:
        writer = csv.writer(fout)
        writer.writerow(fieldnames)
        for row in input_list:
            writer.writerow(row)


def save_sample(img_path, msk, msk_pred, name=''):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    msk = msk.astype(int)
    mskp = msk_pred
    _, axs = plt.subplots(1, 3, figsize=(15,5))
    axs = axs.ravel()

    axs[0].axis('off')
    axs[0].imshow(img/255.)

    axs[1].axis('off')
    axs[1].imshow(msk*255, cmap= 'gray')

    axs[2].axis('off')
    axs[2].imshow(mskp*255, cmap= 'gray')

    plt.savefig(config['save_result'] + name + '.png')
    plt.close()


number_classes = int(config['number_classes'])
device = 'cuda' if torch.cuda.is_available() else 'cpu'
progress_refresh = get_progress_refresh_seconds()
eval_colour = get_config_value('progress_eval_colour', 'yellow')

data_path = config['path_to_testdata']
DIR_IMG  = os.path.join(data_path, 'images')
DIR_MASK = os.path.join(data_path, 'masks')
img_names  = [path.name for path in Path(DIR_IMG).glob('*.jpg')]
mask_names = [path.name for path in Path(DIR_MASK).glob('*.png')]

test_dataset = Crack_loader(img_dir=DIR_IMG, img_fnames=img_names, mask_dir=DIR_MASK, mask_fnames=mask_names)
test_loader  = DataLoader(test_dataset, batch_size = 1, shuffle= False)
print(f'test_dataset:{len(test_dataset)}')

write_audit_event(
    script=SCRIPT_NAME,
    phase='setup',
    event='run_start',
    step=0,
    total_steps=len(test_loader),
    percent=0,
)

Net = TransMUNet(n_classes = number_classes)
Net = Net.to(device)
Net.load_state_dict(torch.load(config['saved_model'], map_location='cpu')['model_weights'])

pred_list = []
gt_list = []
save_samples = True # if save_samples=False, no samples will be saved.

with torch.no_grad():
    print('val_mode')
    times = 0
    Net.eval()
    eval_started = time.time()
    last_eval_audit = eval_started

    eval_bar = tqdm(
        test_loader,
        desc='Evaluate test',
        mininterval=progress_refresh,
        colour=eval_colour,
        bar_format=BAR_FORMAT,
        dynamic_ncols=True,
    )
    for itter, batch in enumerate(eval_bar):
        img = batch['image'].numpy().squeeze(0)
        img_path = batch['img_path'][0]
        msk = batch['mask']
        patch_totensor = ImgToTensor()
        preds = []
            
        start = time.time()
        patches, patch_locs = get_img_patches(img)
        for i, patch in enumerate(patches):
            patch_n = patch_totensor(Image.fromarray(patch))         # torch.Size([3, 256, 256])
            X = (patch_n.unsqueeze(0)).to(device, dtype=torch.float) # torch.Size([1, 3, 256, 256])
            msk_pred = torch.sigmoid(Net(X))                         # torch.Size([1, 1, 256, 256])
            mask = msk_pred.cpu().detach().numpy()[0, 0]             # (256, 256)
            preds.append(mask)
        mskp = merge_pred_patches(img, preds, patch_locs)            # (H, W)
        kernel = np.array(
                [
                    [0, 0, 1, 0, 0],
                    [0, 1, 1, 1, 0],
                    [1, 1, 1, 1, 1],
                    [0, 1, 1, 1, 0],
                    [0, 0, 1, 0, 0],
                ], dtype=np.uint8)
        mskp = cv2.morphologyEx(mskp, cv2.MORPH_CLOSE, kernel,iterations=1).astype(float)
        end = time.time()
        times += (end - start)
        if itter < 237 and save_samples:
            save_sample(img_path, msk.numpy()[0, 0], mskp, name=str(itter+1))

        gt_list.append(msk.numpy()[0, 0])
        pred_list.append(mskp)

        step = itter + 1
        elapsed = time.time() - eval_started
        eta = estimate_eta_seconds(elapsed, step, len(test_loader))
        percent = 100 * step / len(test_loader) if len(test_loader) else 100
        avg_sec = times / step if step else 0
        eval_bar.set_postfix(avg_s='%.3f' % avg_sec, pct='%.1f%%' % percent)

        now = time.time()
        if now - last_eval_audit >= progress_refresh or step == len(test_loader):
            write_audit_event(
                script=SCRIPT_NAME,
                phase='eval',
                event='eval_progress' if step < len(test_loader) else 'eval_end',
                step=step,
                total_steps=len(test_loader),
                percent=percent,
                elapsed_sec=elapsed,
                eta_sec=eta,
            )
            last_eval_audit = now

    avg_time = times / len(pred_list) if pred_list else 0
    print('Running time of each images: %ss' % avg_time)

final_results = []
final_results = cal_prf_metrics(pred_list, gt_list, args.thresh_step)
save_results(final_results, args.output)
save_detailed_results(final_results, args.metrics_output)
write_audit_event(
    script=SCRIPT_NAME,
    phase='eval',
    event='results_saved',
    step=len(pred_list),
    total_steps=len(test_loader),
    percent=100,
    elapsed_sec=times,
    eta_sec=0,
    extra={
        'output': args.output,
        'metrics_output': args.metrics_output,
        'num_thresholds': len(final_results),
    },
)


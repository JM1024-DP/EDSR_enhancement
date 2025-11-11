
import argparse
import template
'''
argparse로 학습/평가 전체 파이프라인의 실행 옵션을 정의하고 파싱
template.set_template(args)로 모델/실험 템플릿을 적용(전형적인 모델 구조/하이퍼파라미터 일괄 세팅)
파싱 후 문자열 기반 옵션 몇 개를 형 변환(e.g. scale, data_train, data_test)
일부 값(특히 0 epoch, 문자열 'True'/'False')에 대해 보정 로직을 적용
'''
parser = argparse.ArgumentParser(description='CNN based pipeline')
# action='store_true' 일 경우 따로 값을 지정 하지 않아도 됨
parser.add_argument('--debug', action='store_true', help='Enables debug mode')
parser.add_argument('--template', default='.', help='You can set various templates in option.py')

# Hardware specifications
parser.add_argument('--n_threads', type=int, default=6, help='number of threads for data loading')
parser.add_argument('--cpu', action='store_true', help='use cpu only')
parser.add_argument('--n_GPUs', type=int, default=1, help='number of GPUs')
parser.add_argument('--seed', type=int, default=1, help='random seed')

# Data specifications
parser.add_argument('--dir_data', type=str, default='../../../dataset', help='dataset directory')
parser.add_argument('--dir_demo', type=str, default='../test', help='demo image directory')
parser.add_argument('--data_train', type=str, default='Local', help='train dataset name')
parser.add_argument('--data_test', type=str, default='Local', help='test dataset name')
parser.add_argument('--data_range', type=str, default='1-900/901-1000', help='train/test data range')
parser.add_argument('--ext', type=str, default='img', help='dataset file extension')
parser.add_argument('--scale', type=str, default='4', help='super resolution scale')
parser.add_argument('--patch_size', type=int, default=192, help='output patch size')
parser.add_argument('--rgb_range', type=int, default=255, help='maximum value of RGB')
parser.add_argument('--n_colors', type=int, default=3, help='number of color channels to use')
parser.add_argument('--chop', action='store_true', help='enable memory-efficient forward')
parser.add_argument('--no_augment', action='store_true', help='do not use data augmentation')

# Model specifications

# Model: Enhanced Deep Residual Networks for Single Image Super-Resolution(EDSR)
parser.add_argument('--model', default='EDSR', help='model name')
parser.add_argument('--act', type=str, default='relu', help='activation function')
parser.add_argument('--pre_train', type=str, default='', help='pre-trained model directory')
parser.add_argument('--extend', type=str, default='.', help='pre-trained model directory')
parser.add_argument('--n_resblocks', type=int, default=16, help='number of residual blocks')
parser.add_argument('--n_feats', type=int, default=64, help='number of feature maps')
parser.add_argument('--res_scale', type=float, default=1, help='residual scaling')
parser.add_argument('--shift_mean', default=True, help='subtract pixel mean from the input')
parser.add_argument('--dilation', action='store_true', help='use dilated convolution')
parser.add_argument('--precision', type=str, default='single', choices=('single', 'half'), help='FP precision for test (single | half)')

# EnhanceNet
parser.add_argument('--n_resblocks_enh', type=int, default=None, help='number of residual blocks for EnhanceNet (if None, use n_resblocks/2)')
parser.add_argument('--n_feats_enh', type=int, default=None, help='number of feature maps for EnhanceNet (if None, use n_feats/2)')
parser.add_argument('--sr_model', type=str, default='EDSR', choices=['EDSR', 'RCAN', 'ELAN'], help='SISR backbone for enhancer stage')

# Option for Residual dense network (RDN)
parser.add_argument('--G0', type=int, default=64, help='default number of filters. (Use in RDN)')
parser.add_argument('--RDNkSize', type=int, default=3, help='default kernel size. (Use in RDN)')
parser.add_argument('--RDNconfig', type=str, default='B', help='parameters config of RDN. (Use in RDN)')

# Option for Residual channel attention network (RCAN)
parser.add_argument('--n_resgroups', type=int, default=10, help='number of residual groups')
parser.add_argument('--reduction', type=int, default=16, help='number of feature maps reduction')

# Training specifications
parser.add_argument('--reset', action='store_true', help='reset the training')
parser.add_argument('--test_every', type=int, default=1000, help='do test per every N batches')
parser.add_argument('--epochs', type=int, default=100, help='number of epochs to train')
parser.add_argument('--batch_size', type=int, default=16, help='input batch size for training')

parser.add_argument('--split_batch', type=int, default=1, help='split the batch into smaller chunks')
parser.add_argument('--self_ensemble', action='store_true', help='use self-ensemble method for test')
parser.add_argument('--test_only', action='store_true', help='set this option to test the model')
parser.add_argument('--gan_k', type=int, default=1, help='k value for adversarial loss')
parser.add_argument('--train_split', type=float, default=0.8, help='ratio of data used for training (rest for validation)')
parser.add_argument('--split_seed', type=int, default=-1, help='seed for deterministic train/val split (<0: random every run)')

# Optimization specifications
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--decay', type=str, default='200', help='learning rate decay type')
parser.add_argument('--gamma', type=float, default=0.5, help='learning rate decay factor for step decay')
parser.add_argument('--optimizer', default='ADAM', choices=('SGD', 'ADAM', 'RMSprop'), help='optimizer to use (SGD | ADAM | RMSprop)')
parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
parser.add_argument('--betas', type=tuple, default=(0.9, 0.999), help='ADAM beta')
parser.add_argument('--epsilon', type=float, default=1e-8, help='ADAM epsilon for numerical stability')
parser.add_argument('--weight_decay', type=float, default=0, help='weight decay')
parser.add_argument('--clip', type=float, default=0, help='gradient clipping threshold (0 = no clipping)')

# Loss specifications
parser.add_argument('--loss', type=str, default='1*L1', help='loss function configuration')
parser.add_argument('--skip_threshold', type=float, default='1e8', help='skipping batch that has large error')
parser.add_argument('--edge_alpha', type=float, default=2.0, help='edge loss alpha (edge weight strength)')
parser.add_argument('--unsharp_size', type=int, default=7, help='Gaussian kernel size for UNSHARP loss')
parser.add_argument('--unsharp_sigma', type=float, default=1.0, help='Gaussian sigma for UNSHARP loss')

# Log specifications
parser.add_argument('--save', type=str, default='test', help='file name to save')
parser.add_argument('--load', type=str, default='', help='file name to load')
parser.add_argument('--resume', type=int, default=0, help='resume from specific checkpoint')
parser.add_argument('--print_every', type=int, default=100, help='how many batches to wait before logging training status')
parser.add_argument('--save_models', action='store_true', help='save all intermediate models')
parser.add_argument('--save_results', action='store_true', help='save output results')
parser.add_argument('--save_gt', action='store_true', help='save low-resolution and high-resolution images together')

# evaluation metric
parser.add_argument('--best_metric', type=str, default='either', choices=('psnr', 'fsim', 'either', 'both'), help='criterion to mark best checkpoint')
parser.add_argument('--log_fsim', action='store_true', help='compute/log FSIM along with PSNR')
parser.add_argument('--edge_metric', action='store_true', help='Use Laplacian edge-based metric only in test mode')

args = parser.parse_args()
template.set_template(args)

#------------추가 argument setting-----------------------------------
'''
.split('+'): +를 기준으로 args.scale 에 입력된 문자열을 분리
map(lambda x: int(x), ...) : list의 각 요소 '2', '3', '4'를 정수형으로 변환(str → int)
args.data_train / args.data_test: 여러 데이터 셋을 동시에 학습/시험 하기 위하여 .split 조건 추가
'''
args.scale = list(map(lambda x: int(x), args.scale.split('+')))
args.data_train = args.data_train.split('+')
args.data_test = args.data_test.split('+')

if args.epochs == 0:
    args.epochs = 1e8

for arg in vars(args):
    if vars(args)[arg] == 'True':
        vars(args)[arg] = True
    elif vars(args)[arg] == 'False':
        vars(args)[arg] = False
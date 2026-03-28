import argparse

def str2bool(x):

    if x.lower() in ('yes','true','t','y','1'):
        return True
    elif x.lower() in ('no','false','f','n','0'):
        return False
    else:
        raise argparse.ArgumentTypeError('boolean value expected')

def params():
    parser = argparse.ArgumentParser()

    parser.add_argument('--num_epochs', default=1000,type=int, help='..')
    parser.add_argument('--num_batches_per_epoch', default=1000,type=int,help='..')
    parser.add_argument('--batch_size', default=20, type=int,help='..')
    parser.add_argument('--dataset_size_train', default=54000, type=int, help='..')
    parser.add_argument('--input_dim_trunk', default=2, type=int, help='Dim of input for trunk net')

    parser.add_argument('--net', default="fluid_model", type=str, help='..')
    parser.add_argument('--hidden_size2', default=40, type=int, help='Parameter T in the paper')
    parser.add_argument('--midtrunk1', default=100, type=int, help='neuron num of hidden layer1 for trunk net')
    parser.add_argument('--midtrunk2', default=100, type=int, help='neuron num of hidden layer2 for trunk net')
    parser.add_argument('--outtrunk', default=200, type=int, help='neuron num of outlayer for trunk net')

    #UNet-bilinear
    parser.add_argument('--bilinear',default=False,type=str2bool,help='..')

    parser.add_argument('--lr1', default=0.0002, type=float, help='Initial learning rate of ADAM-optimizer')
    parser.add_argument('--rho', default=0.0002,type=float,help='rho in SAM Algorithm')

    parser.add_argument('--cuda',default=True, type=str2bool, help='..')
    parser.add_argument('--log', default=True, type=str2bool,help='log models during training (turn off for debugging)')
    parser.add_argument('--load_date_time', default=None, type=str, help='date_time of run to load (default: None)')
    parser.add_argument('--load_index', default=None, type=int, help='index of run to load (default: None)')
    parser.add_argument('--load_optimizer', default=False, type=str2bool, help='load state of optimizer (default: True)')
    parser.add_argument('--load_latest', default=False, type=str2bool, help='load latest version for training (if True: leave load_date_time and load_index None. default: False)')

    parser.add_argument('--imagexsize' ,default=192, type=int, help='Grid resolution in x-direction')
    parser.add_argument('--imageysize', default=192, type=int, help='Grid resolution in y-direction')

    params = parser.parse_args()
    print(f"Parameters: {vars(params)}")

    return params

params = params()

def get_hyperparam_fluid(params):
    return f"fluid model net {params.net}"

def toCuda(x):
    if type(x) is tuple or type(x) is list:
        return [toCuda(xi) if params.cuda else xi for xi in x]
    return x.cuda() if params.cuda else x

def toCpu(x):
    if type(x) is tuple:
        return [xi.detach().cpu() for xi in x]
    return x.detach().cpu()


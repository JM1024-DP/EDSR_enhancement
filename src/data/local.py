import srdata

class Local(srdata.SRData):
    def __init__(self, args, train=True, name='Local', benchmark=False):
        super(Local, self).__init__(args, name=name, train=train, benchmark=benchmark)
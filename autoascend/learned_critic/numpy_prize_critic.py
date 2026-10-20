"""NumPy-only inference for a pinned exported critic; no Torch or API runtime."""
import numpy as np

class NumpyPrizeCritic:
    def __init__(self,model):
        if model.get('kind')!='public_prize_critic_mlp_v1':raise ValueError('Wrong critic schema')
        self.names=model['feature_names'];self.mean=np.asarray(model['mean'],np.float32);self.scale=np.asarray(model['scale'],np.float32)
        if len(self.names)!=len(self.mean) or self.mean.shape!=self.scale.shape or np.any(self.scale<=0):raise ValueError('Invalid preprocessing')
        self.layers=[]
        for layer in model['layers']:
            kind=layer['kind']
            if kind not in ('linear','layer_norm','relu','identity'):raise ValueError('Unknown layer')
            data=dict(layer)
            for name in ('weight','bias'):
                if data.get(name) is not None:
                    data[name]=np.asarray(data[name],np.float32)
                    if not np.isfinite(data[name]).all():raise ValueError('Nonfinite parameters')
            self.layers.append(data)
    def predict(self,features):
        x=np.asarray([[row.get(name,0.) for name in self.names] for row in features],np.float32)
        if not np.isfinite(x).all():raise ValueError('Nonfinite public features')
        x=(x-self.mean)/self.scale
        for layer in self.layers:
            if layer['kind']=='linear':x=x@layer['weight'].T+layer['bias']
            elif layer['kind']=='layer_norm':
                x=(x-x.mean(axis=-1,keepdims=True))/np.sqrt(x.var(axis=-1,keepdims=True)+layer['eps'])
                if layer.get('weight') is not None:x=x*layer['weight']
                if layer.get('bias') is not None:x=x+layer['bias']
            elif layer['kind']=='relu':x=np.maximum(x,0.)
        result=x.reshape(-1)
        if not np.isfinite(result).all():raise ValueError('Nonfinite prediction')
        return result

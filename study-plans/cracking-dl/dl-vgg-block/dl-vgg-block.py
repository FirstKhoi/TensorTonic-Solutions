import numpy as np

def vgg_block(x: list, W1: list, b1: list, W2: list, b2: list) -> dict:
    def valid_conv(values,kernels,biases):
        out_channels,_,kh,kw=kernels.shape; height=values.shape[1]-kh+1; width=values.shape[2]-kw+1; output=np.empty((out_channels,height,width))
        for channel in range(out_channels):
            for row in range(height):
                for column in range(width): output[channel,row,column]=np.sum(values[:,row:row+kh,column:column+kw]*kernels[channel])+biases[channel]
        return output
    values=np.asarray(x,dtype=np.float64); first=np.maximum(0.0,valid_conv(values,np.asarray(W1,dtype=np.float64),np.asarray(b1,dtype=np.float64))); second=np.maximum(0.0,valid_conv(first,np.asarray(W2,dtype=np.float64),np.asarray(b2,dtype=np.float64)))
    pool=np.empty((second.shape[0],second.shape[1]//2,second.shape[2]//2))
    for channel in range(pool.shape[0]):
        for row in range(pool.shape[1]):
            for column in range(pool.shape[2]): pool[channel,row,column]=np.max(second[channel,2*row:2*row+2,2*column:2*column+2])
    return {"conv1":np.round(first,4).tolist(),"conv2":np.round(second,4).tolist(),"pool":np.round(pool,4).tolist()}
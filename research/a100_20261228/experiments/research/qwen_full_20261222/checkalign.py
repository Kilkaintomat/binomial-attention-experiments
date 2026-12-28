from big22 import *
for tag in ['17b','4b']:
    t=VT(fetch(tag));ref=VT('pretrained')
    for dep in [1,8,12,16,32]:
        z=dataset(t,dep);orig=dataset(ref,dep)
        for key in ['src','y','p','q']:assert np.array_equal(z[key],orig[key]),(tag,dep,key)
    print(tag,'aligned')

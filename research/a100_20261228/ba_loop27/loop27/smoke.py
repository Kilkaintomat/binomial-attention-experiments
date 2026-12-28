from .base import *
from .train import train, er_init,er_model,er_config,Dataset,ertrain,replace
from .speed import model_for,runner,batch_for,neighbors
from .evalmaze import dataset,evaluate
def main():
    assert DEV=='cpu' and 'smoke' in str(OUT)
    print('shared',equal_test(DEV),flush=True)
    for m in (Y,X,F,R):
        p=train(m,11,.001,m,2,tiny=True)
        net,h=load(m,11,p)
        print(m,net.parameter_count(),flush=True)
    print(evaluate(R,11,dataset(8,'validation'),net,h,(2,1,False,False),'tiny')['metrics'][0])
    er_init()
    for m in ('R16-one','F4-bin'):
        net,h=er_model(m,11)
        print(net.operations())
        print(ertrain.predict(net,Dataset('er','test_far',32,limit_graphs=2),torch.device('cpu'))[0]['balanced_accuracy'])
    c=replace(er_config(11,True),completion_steps=2)
    assert ertrain.train(c,train_data=Dataset('er','train',limit_graphs=20),validation=Dataset('er','validation',limit_graphs=10))['status']=='completed'
    for side in (8,12,16,32):
        batch=batch_for(side,2);idx,mask=neighbors(batch['mask'])
        assert mask.sum()==batch['mask'].sum()
    batch=batch_for(8,2)
    for m in (R,F,X,Y):
        net,h,t,r=model_for(m,64)
        print(m,'horizon',t,r)
        adjust(net,m,4,1 if m==R else 4)
        mode='sdpa' if m==R else 'sparse'
        ref=net(batch);ref.sum().backward();gold=net.embedding.weight.grad.clone()
        net.zero_grad()
        out=runner(net,batch,mode,True)();out.sum().backward()
        print('optimized',mode,'output',float((out-ref).abs().max().detach()),'grad_rel',float((net.embedding.weight.grad-gold).norm()/gold.norm()))
        assert torch.allclose(out,ref,rtol=.002,atol=.002)
        assert (net.embedding.weight.grad-gold).norm()<.01*gold.norm()
    assert [len(list(grid(m,12))) for m in (R,F,M,X,Y)]==[8,8,8,14,14]
    print('smoke passed')
if __name__=='__main__':main()

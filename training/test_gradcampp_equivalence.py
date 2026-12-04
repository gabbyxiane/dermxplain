# Train-free check on a real MobileNetV3 graph with random head weights: closed form vs autodiff Grad-CAM++
import os; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np, tensorflow as tf
base=tf.keras.applications.MobileNetV3Large(input_shape=(224,224,3),include_top=False,weights=None)
x=tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output); out=tf.keras.layers.Dense(6,name="logits")(x)
m=tf.keras.Model(base.input,out); fm=tf.keras.Model(m.input,[m.get_layer("gap").input,m.output])
w=m.get_layer("logits").get_weights()[0]
def closed(A,c):
    g=w[:,c]/(A.shape[0]*A.shape[1]); d=2+g*A.sum((0,1)); a=np.where(abs(d)>1e-8,1/d,0)
    cam=np.maximum((A*(a*np.maximum(g,0))).sum(-1),0); return cam/cam.max()
def auto(img,c):
    with tf.GradientTape() as t:
        A,l=fm(img); t.watch(A); S=tf.exp(l[0,c])   # exp score: Grad-CAM++ eq. 19 uses dY/dA with Y=exp(S)
    gY=t.gradient(S,A)[0].numpy(); A=A[0].numpy(); Y=float(tf.exp(l[0,c]))
    g=gY/Y                                           # dS/dA recovered from autodiff
    # general Grad-CAM++ alpha with exponential: num=g^2, den=2g^2+sum(A)g^3 ; weights = sum alpha*relu(dY/dA)
    num=g**2; den=2*g**2+A.sum((0,1),keepdims=True)*g**3
    al=np.where(den!=0,num/np.where(den!=0,den,1),0); wk=(al*np.maximum(gY,0)).sum((0,1))
    cam=np.maximum((A*wk).sum(-1),0); return cam/cam.max()
rs=[]
for s in range(20):
    img=tf.random.uniform((1,224,224,3),0,255,seed=s); A,l=fm(img); c=int(np.argmax(l[0]))
    a,b=closed(A[0].numpy(),c),auto(img,c); rs.append(np.corrcoef(a.ravel(),b.ravel())[0,1]); 
print("min r = %.6f, max abs diff = %.2e"%(min(rs), max(abs(closed(fm(tf.random.uniform((1,224,224,3),0,255,seed=99))[0][0].numpy(),0)-auto(tf.random.uniform((1,224,224,3),0,255,seed=99),0)).ravel())))
img=tf.random.uniform((1,224,224,3),0,255,seed=99); A,l=fm(img)
for c in range(6):
    a,b=closed(A[0].numpy(),c),auto(img,c)
    print(c, "maxdiff %.2e"%np.nanmax(abs(a-b)), "nan:", np.isnan(a).any(), np.isnan(b).any())

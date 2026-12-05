import os; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np, json, tensorflow as tf, sys
sys.argv=['x']
base=tf.keras.applications.MobileNetV3Large(input_shape=(224,224,3),include_top=False,weights=None)
x=tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output); out=tf.keras.layers.Dense(6,name="logits")(x)
m=tf.keras.Model(base.input,out); fm=tf.keras.Model(m.input,[m.get_layer("gap").input,m.output])
w=m.get_layer("logits").get_weights()[0]
img=np.random.default_rng(3).uniform(0,255,(1,224,224,3)).astype("float32"); A,l=fm(img); A=A[0].numpy()
def closed(A,c):
    g=w[:,c]/49; d=2+g*A.sum((0,1)); a=np.where(abs(d)>1e-8,1/d,0)
    cam=np.maximum((A*(a*np.maximum(g,0))).sum(-1),0); return cam/cam.max()
CL=["scabies","tinea","atopic_dermatitis","psoriasis","melanocytic_nevus","suspicious_malignant"]
def triage(p):
    o=np.argsort(p)[::-1]; c1,p1,p2=CL[o[0]],p[o[0]],p[o[1]]
    if p1<0.5 or p1-p2<0.10: return "urgent_referral"
    if c1=="suspicious_malignant": return "emergency_referral" if p1>=0.7 else "urgent_referral"
    if c1=="melanocytic_nevus":
        if p[CL.index("suspicious_malignant")]>=0.165: return "prompt_rhu"
        return "self_manageable" if p1>=0.7 else "prompt_rhu"
    return "prompt_rhu"
rng=np.random.default_rng(0); cases=[]
for _ in range(2000):
    p=rng.dirichlet(rng.uniform(0.1,3,6)); cases.append(dict(p=p.tolist(),tier=triage(p)))
json.dump(dict(feats=A.ravel().tolist(),dense=w.tolist(),cams=[closed(A,c).ravel().tolist() for c in range(6)],cases=cases),open("parity.json","w"))
print("dumped")

"""Deterministic teaching experiments. No external dependencies."""
import math, random
from math import exp, log, sqrt

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def soft(a):
    z=[exp(x-max(a)) for x in a]
    return [v/sum(z) for v in z]
def sig(x): return 1/(1+exp(-max(-700,min(700,x))))
def ln(x): return log(max(1e-300,x))
def mat(title,r,c,x): return [title,list(r),list(c),[list(row) for row in x]]
def frame(t,m,*maps,n=''): return dict(t=t,m=m,maps=maps,n=n)
def cols(k): return ['d'+str(i+1) for i in range(k)]
def train(lr,steps=60): return [('lr','学习率 η',0,5,.05,lr),('steps','训练步数',1,160,1,steps)]
seed=('seed','随机种子',0,999,1,42)
temp=('T','温度 T',.2,5,.1,1)
spec={}
def experiment(key,name,en,desc,params,metrics,formula,data,question,answer,ref):
    def register(fn):
        spec[key]=dict(name=name,en=en,desc=desc,params=params,metrics=metrics,formula=formula,data=data,q=question,a=answer,ref=ref,fn=fn)
        return fn
    return register

@experiment('attention','自注意力','Self-Attention','选择一个词，观察它如何从整句中汇集信息。',[temp,('mask','因果掩码',0,1,1,0),('scale','除以 √dₖ',0,1,1,1),('gain','投影强度 g',0,3,.1,1)],['平均熵 · nat','最大权重','未来注意力占比'],
'A = softmax(QKᵀ / (√dₖ T) + M)   ·   Y = AV',
'单头前向计算，dₖ = 4。固定人造词向量 X，Q = gX，K 将 X 每行的四维按 2、1、4、3 重排，V = X。关闭缩放把 √dₖ 换成 1。因果掩码将未来位置设为 −∞。每行是一个查询，列是被关注的词。未来占比取各行上三角质量的平均。没有训练语言模型。',
'将 g 调到 0，开启掩码。第 3 个词能看到哪些位置？','前三列各 1/3，之后全为 0。可见位置的分数相等。','1706.03762')
def attention(T,mask,scale,gain):
    w='小猫 坐 在 窗边 看 着 飞鸟'.split()
    x=[[2,.5,0,-1],[0,1,1,0],[0,.5,0,1],[1,0,2,1],[2,0,1,2],[0,1,0,.5],[.5,2,2,0]]
    q=[[gain*v for v in row] for row in x]
    k=[[b,a,d,c] for a,b,c,d in x]
    s=[[dot(a,b)/((2 if scale else 1)*T) for b in k] for a in q]
    A=[soft([v if j<=i or not mask else -math.inf for j,v in enumerate(row)]) for i,row in enumerate(s)]
    y=[[dot(row,c) for c in zip(*x)] for row in A]
    return [frame(0,[-sum(v*ln(v) for row in A for v in row)/7,max(map(max,A)),sum(sum(r[i+1:]) for i,r in enumerate(A))/7],
        mat('注意力权重 A',w,w,A),mat('掩码前分数',w,w,s),*[mat(t,w,cols(4),a) for t,a in [('查询 Q',q),('键 K',k),('值 V = X',x),('输出 Y',y)]])]

@experiment('embedding','词向量','Embedding','训练一个 Skip-gram 模型，看共享语境如何改变词的距离。',[*train(1,90),seed,('noise','跨组语料次数',0,8,1,0)],['交叉熵','猫狗余弦','猫车余弦'],
'p(j|i) = softmax(U Eᵢ)ⱼ   ·   L = −mean log p(j|i)',
'中心词为猫、狗、车、船。猫狗各和吃、睡配对，车船各和开、停配对，每对重复 3 次。跨组次数给猫额外配开、停。E 和 U 均为 4×3，每项均匀初始化于 ±0.3。全批量同时更新，余弦仅比较 E。',
'增加跨组次数后，猫更像车了吗？换种子重试。','上下文分布越接近，预测通常越相似。小样本和随机初始化使余弦未必单调变化。','1301.3781')
def embedding(lr,steps,seed,noise):
    rng=random.Random(seed)
    E,U=[[[rng.uniform(-.3,.3) for _ in range(3)] for i in range(4)] for _ in range(2)]
    C=[[3,3,noise,noise],[3,3,0,0],[0,0,3,3],[0,0,3,3]]
    w='猫狗车船'; z='吃睡开停'; out=[]
    for t in range(steps+1):
        P=[soft([dot(e,u) for u in U]) for e in E]
        N=24+noise*2
        loss=-sum(dot(c,map(ln,p)) for c,p in zip(C,P))/N
        D=[[(sum(c)*v-y)/N for v,y in zip(p,c)] for p,c in zip(P,C)]
        G=[[dot(d,u) for u in zip(*U)] for d in D]
        H=[[dot(d,e) for e in zip(*E)] for d in zip(*D)]
        S=[[dot(a,b)/max(1e-16,sqrt(dot(a,a)*dot(b,b))) for b in E] for a in E]
        out.append(frame(t,[loss,S[0][1],S[0][2]],mat('余弦相似度',w,w,S),mat('预测概率',w,z,P),mat('配对次数',w,z,C),mat('词向量 E',w,cols(3),E),mat('上下文 U',z,cols(3),U),mat('∇E',w,cols(3),G),mat('∇U',z,cols(3),H)))
        for X,B in [(E,G),(U,H)]:
            for a,b in zip(X,B):
                for i,g in enumerate(b): a[i]-=lr*g
    return out

@experiment('sft','监督微调','SFT','改变提示词的损失权重，观察共享参数如何影响回答。',[*train(.5),('alpha','提示权重 α',0,3,.1,0),('bad','错误答案数',0,10,1,1)],['加权损失','正确回答概率','梯度 ∂L/∂w'],
'L = (α CEₚ + CEᵣ) / (α + 1)   ·   p(A) = σ(w)',
'10 条两位置序列。提示目标全部为 B，回答目标默认 9 个 A、1 个 B。共享一个二元输出头，初始 w = −1，两个位置都预测 σ(w)。A 是期望回答。用全批量交叉熵模拟微调中的标签掩码，刻意制造参数冲突。没有预训练模型。',
'错误数为 1 时，α 从 0 改为 1，最优 p(A) 如何变化？','加权标签均值从 0.9 降到 0.45。真实模型能根据上下文区分位置。','2203.02155')
def sft(lr,steps,alpha,bad):
    w=-1; r=1-bad/10; out=[]
    for t in range(steps+1):
        p=sig(w); a=-ln(1-p); b=-r*ln(p)+(1-r)*a
        g=p-r/(alpha+1)
        out.append(frame(t,[(alpha*a+b)/(1+alpha),p,g],mat('按位置分解',['提示','回答'],['目标 A','预测 A','CE','梯度贡献'],[[0,p,a,alpha*p/(1+alpha)],[r,p,b,(p-r)/(1+alpha)]]),mat('共享参数',['输出头'],['w','∇w','Δw'],[[w,g,-lr*g]])))
        w-=lr*g
    return out

@experiment('dpo','直接偏好优化','DPO','对比当前策略和冻结参考策略，追踪偏好如何改变概率。',[*train(.4),('beta','系数 β',.1,3,.1,.5),('ref','参考 p(A)',.05,.95,.05,.3),('flip','反向偏好数',0,10,1,1)],['偏好损失','策略 p(A)','相对对数优势'],
'δ = log(πA/πB) − log(π₀A/π₀B)   ·   L = −mean log σ(±βδ)',
'同一个问题有两个候选回答 A、B。10 次偏好中，反向表示更喜欢 B，使用负号。策略从参考分布开始，仅更新二元 logit w，πA = σ(w)。参考策略始终固定。隐式奖励取 β log(π/π₀)。',
'为什么反向数为 5 时曲线完全水平？','初始两种偏好的梯度大小相同、方向相反。此时预测偏好为 0.5，和标签频率一致。','2305.18290')
def dpo(lr,steps,beta,ref,flip):
    w=w0=ln(ref/(1-ref)); out=[]; r=1-flip/10
    for t in range(steps+1):
        p=sig(w); d=w-w0; h=sig(beta*d); g=beta*(h-r)
        out.append(frame(t,[-r*ln(h)-(1-r)*ln(1-h),p,d],mat('策略对照','AB',['参考','当前','隐式奖励'],[[ref,p,beta*ln(p/ref)],[1-ref,1-p,beta*ln((1-p)/(1-ref))]]),mat('偏好梯度',['A ≻ B'],['标签','预测','w','∇w'],[[r,h,w,g]])))
        w-=lr*g
    return out

@experiment('distill','知识蒸馏','Distillation','混合软目标与硬标签，检验错误教师对学生的影响。',[*train(.5),temp,('mix','蒸馏权重 λ',0,1,.05,.8),('wrong','错误教师',0,1,1,0)],['总损失','学生 p(A)','教师 KL · T'],
'L = (1−λ) CE(A,p₁) + λ T² KL(qₜ ‖ pₜ)',
'一个三分类样本，硬标签 A。教师固定 logits 为 [4,2,−1]，错误模式交换前两项。学生仅有三个可训练 logits，从零开始。qₜ、pₜ 是分别除以温度后归一化的教师和学生分布。预测时用 T = 1。',
'错误教师且 λ = 1 时，训练损失很低能说明预测正确吗？','不能。学生学到了教师的错误排序。降低 λ 可增加硬标签的影响。','1503.02531')
def distill(lr,steps,T,mix,wrong):
    u=[2,4,-1] if wrong else [4,2,-1]; z=[0]*3; out=[]
    q=soft([v/T for v in u])
    for t in range(steps+1):
        p=soft([v/T for v in z]); a=soft(z)
        kl=sum(x*(ln(x)-ln(y)) for x,y in zip(q,p))
        g=[(1-mix)*(v-(i==0))+mix*T*(p[i]-q[i]) for i,v in enumerate(a)]
        out.append(frame(t,[mix*T*T*kl-(1-mix)*ln(a[0]),a[0],kl],mat('类别概率','ABC',['教师 T','学生 T','学生 1','硬标签'],zip(q,p,a,[1,0,0])),mat('输出层','ABC',['教师','学生','∇学生'],zip(u,z,g))))
        z=[v-lr*b for v,b in zip(z,g)]
    return out

@experiment('agent','工具调用','Agent Tool Calling','让规则代理查询库存并计算报价，检查每次调用与错误恢复。',[('item','商品编号',1,3,1,1),('qty','购买数量',1,8,1,3),('budget','调用预算',1,5,1,3),('invalid','首次参数错误',0,1,1,1),('retry','允许重试',0,1,1,1)],['剩余预算','错误次数','成功标记'],
'状态 → 选择工具 → 校验参数 → 返回观察 → 下一状态',
'本地规则状态机，模拟两种工具。lookup(id: int) 查单价和库存，quote(price: int, qty: int) 计算总价。商品 1、2、3 的单价为 12、20、7，库存为 5、2、8。错误模式把首次 id 转成字符串。一次调用消耗一个预算，不下单、不联网、无 LLM。',
'开启参数错误，预算设成 2，为什么恢复后仍未成功？','首次失败和重试共用了两次调用，还需要一次报价。缺货则直接终止。','2210.03629')
def agent(item,qty,budget,invalid,retry):
    stock={1:(12,5),2:(20,2),3:(7,8)}
    def lookup(id):
        if type(id)!=int or id not in stock: raise ValueError('id 必须是有效整数')
        return stock[id]
    def quote(price,qty):
        if any(type(v)!=int or v<=0 for v in (price,qty)): raise ValueError('需要正整数')
        return price*qty
    out=[]; err=ok=price=count=total=0; trace=[]
    def record(t,msg):
        trace.append(msg)
        out.append(frame(t,[budget-t,err,ok],mat('状态记录',['商品 '+str(item)],['需求','单价','库存','总价'],[[qty,price,count,total]]),mat('模拟目录','123',['单价','库存'],stock.values()),n='\n'.join(trace)))
    record(0,'请求商品 %s × %s，未知数值以 0 占位。'%(item,qty))
    for t in range(1,budget+1):
        end=False
        if not price:
            arg=str(item) if invalid and t==1 else item
            msg=f'lookup(id={arg!r}) → '
            try:
                price,count=lookup(arg); msg+=f'单价 {price}，库存 {count}'
                if count<qty: msg+=' · 缺货，停止'; end=True
            except ValueError as ex:
                err+=1; end=not retry; msg+=str(ex)+(' · 停止' if end else ' · 请求修正')
        else:
            total=quote(price,qty); ok=1; end=True
            msg=f'quote(price={price}, qty={qty}) → {total} · 完成'
        if t==budget and not end: msg+=' · 预算耗尽'
        record(t,msg)
        if end: break
    return out

@experiment('rl','强化学习','Q-Learning','在一条走廊中学习策略，观察探索不足怎样困住代理。',[('episodes','训练回合',1,160,1,70),('eps','探索率 ε',0,1,.05,.3),('gamma','折扣 γ',0,1,.05,.9),('lr','学习率 η',0,1,.05,.5),seed],['近十回合均值','本轮回报','贪心回报'],
'Δ = r + γ max Q(s′,a′) − Q(s,a)   ·   Q ← Q + ηΔ',
'位置 0 至 5，每轮从 2 开始，进入 0 得 0.1，进入 5 得 1，均终止且无后续价值。其他步奖励 0。最多采样 12 步，截断保留自举。初始 Q 全零，平局向左。ε 概率随机，否则贪心。回报为奖励之和。第 0 轮训练统计占位为零。',
'将 ε 设为 0，为什么很难发现右端的大奖励？','平局向左，左端小奖励逐步加强这个选择。提高探索率并切换种子查看何时首次到达右端。','1312.5602')
def rl(episodes,eps,gamma,lr,seed):
    rng=random.Random(seed); Q=[[0.,0.] for _ in range(6)]; out=[]; rewards=[]
    def policy(s): return int(Q[s][1]>Q[s][0])
    def walk(train):
        s=2; path=[s]; delta=0
        for _ in range(12):
            a=rng.randrange(2) if train and rng.random()<eps else policy(s)
            j=s+2*a-1; path.append(j)
            r={0:.1,5:1}.get(j,0)
            delta=r+gamma*max(Q[j])-Q[s][a]
            if train: Q[s][a]+=lr*delta
            s=j
            if r: break
        return r,' → '.join(map(str,path)),delta
    for t in range(episodes+1):
        r,path,d=walk(True) if t else (0,'尚未采样',0)
        if t: rewards.append(r)
        g,p,_=walk(False)
        out.append(frame(t,[sum(rewards[-10:])/max(1,min(t,10)),r,g],mat('动作价值 Q','1234',['向左','向右'],Q[1:5]),mat('贪心策略','1234',['向左','向右'],[[1-policy(s),policy(s)] for s in range(1,5)]),n=f'训练轨迹  {path}（末步 Δ = {d:.5f}）\n贪心轨迹  {p}'))
    return out

@experiment('risk','风险预测','Risk Prediction','训练错误预测器，用留出集检查告警阈值和漏报的关系。',[*train(.5,80),('threshold','告警阈值 τ',0,1,.05,.5),('shift','测试分布偏移',0,1,1,0),seed],['训练 BCE','测试 BCE','测试召回率'],
'p = σ(w₀ + w₁x₁ + w₂x₂)   ·   ∇L = mean[(p−y)x]',
'合成答题记录。难度 x₁ 和不确定度 x₂ 独立均匀取自 [−1,1]。按 σ(−1 + 2x₁ + 3x₂) 抽样错误标签 y。先生成 120 条训练记录再生成 60 条测试记录。偏移模式仅反转测试标签生成式中 x₂ 的符号。零初始化逻辑回归，p ≥ τ 则告警。无正例时召回记 0。测试集仅作演示，调参后不可当独立评测。',
'将阈值降到 0，召回率升到 1 是否代表模型更好？','所有样本都会告警。比较混淆矩阵里的误报数，训练和测试损失均不随阈值改变。','1706.04599')
def risk(lr,steps,threshold,shift,seed):
    rng=random.Random(seed); X=[]; Y=[]; out=[]; w=[0]*3
    for i in range(180):
        a,b=rng.uniform(-1,1),rng.uniform(-1,1)
        X.append([1,a,b]); Y.append(int(rng.random()<sig(-1+2*a+(-3 if shift and i>=120 else 3)*b)))
    for t in range(steps+1):
        P=[sig(dot(w,x)) for x in X]; losses=[-ln(p if y else 1-p) for p,y in zip(P,Y)]
        g=[sum((p-y)*v for p,y,v in zip(P,Y,c))/120 for c in zip(*X[:120])]
        cm=[[0,0],[0,0]]
        for y,p in zip(Y[120:],P[120:]): cm[y][int(p>=threshold)]+=1
        out.append(frame(t,[sum(losses[:120])/120,sum(losses[120:])/60,cm[1][1]/max(1,sum(cm[1]))],mat('测试混淆矩阵',['正确','错误'],['放行','告警'],cm),mat('参数与梯度',['偏置','难度','不确定度'],['w','∇w'],zip(w,g)),mat('测试前六条','123456',['难度','不确定度','错误','预测'],[X[i][1:]+[Y[i],P[i]] for i in range(120,126)])))
        w=[v-lr*d for v,d in zip(w,g)]
    return out

def run(key,params=None):
    s=spec[key]; p={k:d for k,l,a,b,h,d in s['params']}
    if params is not None:
        if not isinstance(params,dict) or params.keys()-p.keys(): raise ValueError('未知参数')
        p.update(params)
    for k,l,a,b,h,d in s['params']:
        v=p[k]
        if type(v) not in (int,float) or not a<=v<=b or abs(v/h-round(v/h))>1e-7: raise ValueError(l+' 超出范围或步长错误')
        p[k]=int(v) if h==1 else round(v,6)
    return dict(version=1,key=key,params=p,metrics=s['metrics'],frames=s['fn'](**p))

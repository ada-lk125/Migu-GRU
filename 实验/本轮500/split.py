from .pool import *
a=read(D+'扩展.jsonl')
def key(q):
 s=tpl(q)
 s=re.sub('^好的|^看一下|^我想看|^我要看|^请问|^查看|^帮我|^查询','',s)
 for z in '效力过哪支|效力最久|效力过哪些|赛程安排|后期的?赛程|后续赛程|最新排名|主教练是谁|打什么位置|打哪些位置|踢什么位置|司职什么位置|技术特点是什么|球队大名单|赛程表|积分榜|首发阵容|比赛时间|直播回放|男单排名|世界排名|排名情况|场均数据|生涯数据|总得分|几局几胜|几分制|是左手|哪个国家的'.split('|'):
  if re.search(z,s):return z
 if re.search('vs|对阵|对战',s):
  s=re.sub('^.*?(?:vs|对阵|对战).*?(?=全场|回放|直播|录像|比分|赛果|谁赢|几点|比赛时间|集锦|首发|数据)','双',s)
 return s
def links(r):
 q=r['input'];keys={'h'+v for v in r['his']+[hashlib.sha256(q.encode()).hexdigest()[:20]]}
 keys.add('t'+key(q))
 ns=sorted(set(rx.findall(norm(q))))
 if len(ns)>=2:keys.add('e'+''.join(ns))
 if r['event']:keys.add('m'+r['event'])
 return keys
ban='电视剧|综艺|电视|动画|电影|手游|什么用|你觉得|概率|可能|预计|伤停|你能|怎么打开|怎么判断有没有|判断是否|我想知道你|你们|视频软件|唱歌|怎么取消|咪咕积分|咪咕视频|播放不了|直播间|解说员|现场票|频道|打不开|考研|名人堂|怎么分辨|那一场|我刚才|这个|那个|别的|哪部|上一条|怎么操作|另外|大概|分析比分|这支|本次比赛|对手的|怎么设置|充会员|会不会|明天.*比分|今晚.*比分|今天.*预测|哪一场直播|哪个台|哪台|怎么练|怎么选|何时创立|开播时间|竞技场规则|在哪个平台|奥特曼|熊出没|喜羊羊|广告|是不是|街舞|翻牌|春晚|动画片|什么时候播|什么时候更新|回放功能|直播软件|免费|人物角色|为什么没有|个人资料怎么|修改个人|年龄问题|谁能赢|战力|手游|什么时候上映|赛程.*积分|积分.*赛程|怎么样了|为什么看不了|咪咕直播|是做什么|运动鞋|怎么购买|什么牌子|怎么看待|规则.*区别|怎么退出|赛制和|直播有没有|哪里能看|我想知道一下|怎么开通|近期伤病|预计|要钱|能看吗|有没有.*版权|奥运金牌|场均.*排名|年龄限制'
def usable(r):
 q=r['input'];y=r['y']
 if re.search(ban,q) or len(q)>36 or re.match('他|我说|这|那|本场|^别的|其他|现在是|还有|^如何|^你|^为什么|^什么|^好的，(查看)?(其他|比赛|相关|更多|详细|双方|各队|两支|他们|该|今天的比赛|上场|同场)',q):return False
 if y==[30] and q.endswith('直播') and len(norm(q))<9:return False
 if y==[36] and not re.search('规则|怎么判|如何判|几局几胜|赛制|几分制|打几局|怎么计分',q):return False
 if y==[2] and not re.search('赛程|比赛|赛事|赛历|几点|对阵|下一场|开赛|签表|开打|打谁|场次|对手',q):return False
 if y==[3] and re.search('能否|下轮|如果|建议|前瞻|估计|看好|赢面|隐藏|概率|赔率|怎么分析|胜率|预计|分析|盘口',q):return False
 if y==[40] and not re.search('身高|国籍|出生|几岁|多高|个人资料|年龄|哪国|臂展',q):return False
 return True
idx=[i for i,r in enumerate(a) if usable(r)]
R=random.Random(42);R.shuffle(idx)
taken=set();pick=[]
def take(ids,n):
 for i in ids:
  if not n:break
  if links(a[i])&taken:continue
  taken.update(links(a[i]));pick.append(i);n-=1
take(idx,300)
for g in [[2,3],[5,30],[5],[6],[12],[10,11],[2,8],[10,12]]:
 take([i for i in idx if a[i]['y']==g],30)
take([i for i in idx if a[i]['y'][0] not in [30,2,10,11,3]],min(100,500-len(pick)))
take([i for i in idx if a[i]['y'][0] in [3,2,10,11]],500-len(pick))
take(idx,940-len(pick))
if __name__=='__main__':
 for j,i in enumerate(pick):
  if int(__import__('sys').argv[1])<=j<int(__import__('sys').argv[2]):print(str(j)+'.'+','.join(map(str,a[i]['y']))+a[i]['input'],end='|')
 print(len(idx),len(pick))

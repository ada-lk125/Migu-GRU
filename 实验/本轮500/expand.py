from .pool import *
a=read(D+'池.jsonl');raw=read(D+'原始筛选.jsonl')
old=[x['input'] for f in glob.glob('数据/*.jsonl') for x in read(f) if 'input'in x]
H=set(json.load(gzip.open('数据/排重.json.gz')));T=set(map(tpl,old))|{r['t'] for r in a}
random.Random(33).shuffle(raw)
for r in raw:
 q=r['input'];t=tpl(q)
 if not 6<=len(q)<=42 or not t or not norm(q) or t in T or fingerprint(q) in H or re.search('预测|这个|他们|这场|两个队|两队|他俩|这两|上述|其余|电影|电视|节目|频道|几点钟方向|预约|胜率|赔率|这次|^他|^她|本场|机票|付费|会员|怎么开通|学校|推测|推荐|概率|可能|猜|会赢|有望|胜负彩|博彩|怎么隐藏|设置',q):continue
 y=label(q.lower().replace('好的，',''))
 for pat,v in [('什么位置|哪个位置|哪些位置|司职',(50,)),('主教练是|谁是.*主教练',(22,)),('上一场.*比分|最近.*比分|近.*场.*战绩|近.*场.*比分|历史交锋.*战绩|上次.*比分|近.*场.*交手记录|最近一次.*比分',(2,3)),('得分榜|射手榜|助攻榜|篮板榜',(10,12)),('臂展|哪年出生|出生地|哪国的|哪国球员',(40,)),('打法特点|打球风格|技术特点',(41,)),('球员名单|队员名单|大名单',(21,)),('精彩集锦|全场精彩|比赛集锦|全场比赛$|全场录像|全场回放|全场录播|比赛录播',(30,)),('过哪些球队|曾经效力|效力过',(24,)),('队徽是|队徽图',(43,)),('队服颜色|球衣颜色',(46,)),('比赛用时|判罚|怎么计分|几局几胜|打几局|打几节|越位是什么|什么是越位|几分制|每节多久|黄牌.*停赛',(36,)),('进球集锦|绝杀视频|红牌回放',(5,30)),('得多少分|拿到多少分|得分数据|场均得分|几个进球|多少粒进球',(12,)),('阵型变化',(78,)),('下一轮.*谁|对阵情况|对阵图|签表|比赛列表|几点开赛|赛历|赛成表|对阵名单|何日开赛|几时开|比赛表|比赛日历',(2,))]:
  if re.search(pat,q):y=v;break
 if not y:continue
 T.add(t);a.append(dict(r,t=t,y=list(y)))
dump('扩展',a);print(len(a),collections.Counter(tuple(r['y']) for r in a[1106:]))

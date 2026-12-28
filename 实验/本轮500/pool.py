import json,random,re,hashlib,gzip,collections,unicodedata,glob
from 数据封存 import fingerprint
D='数据/本轮500/'
read=lambda f:[json.loads(l) for l in open(f)]
p=json.load(open('GRU/目录.json'))
def dump(f,a):
 with open(D+f+'.jsonl','w') as w:
  for x in a: print(json.dumps(x,ensure_ascii=False),file=w)
def label(q):
 def m(s):return re.search(s,q)
 if len(q)<5 or m('预测|分析一下比分|胜率|赔率|竞彩|概率|推荐|可能|会赢|谁能|有望|推测|能赢|猜|你觉得|如果|电影|电视剧|会员|动画|彩票|篮球鞋|哪里买|几点钟方向|^好的|^是的|^这场|^他|^她|^刚才|^两队|^那场|^他们|^我说|^有没有回放|^哪个频道|^下一场|^今天的比赛$|你刚|上述|刚刚说|这个|他俩|上一条|这个|这两个|此场|本场|这些|这几场|上面|之前说|上一个|前面|^现在几|^比赛|^第.场|^昨天的比赛|^今天的直播|^我想看比赛|^双方|^多少|^视频|^哪个队赢'):return
 tm=m('赛程|对阵表|对战表|赛历|开赛时间|比赛时间|比赛安排|开球时间|几点|什么时候|何时|哪天|几号(?!球衣)|下一场|下场比赛|下轮对手|对手是谁|什么时候打|比赛日程|何时开打|今天有.*比赛|今天.*哪些比赛|什么时候开|场次安排|有比赛吗|有.*比赛吗|比赛日期|有没有比赛|对阵谁|打谁|和谁打|什么时候踢')
 vd=m('回放|录像|集锦|重播|回看|视频|全场录播|录播|在哪看直播|怎么看直播|直播入口|直播地址|完整回顾|精彩片段|直播$')
 ev=m('进球|扑救|犯规|绝杀|扣篮|点球|三分球|破门|红牌|黄牌|进的球|助攻|扑点|绝平|射门|盖帽|失误|扳平|帽子戏法|抢断')
 sc=m('比分|赛果|比赛结果|谁赢|几比几|谁胜|赢了没|赢了吗|谁获胜|谁输了|谁拿下了比赛|胜负结果|谁赢得了比赛')
 if vd:
  if tm and m('直播时间|直播几点|几点.*直播|什么时候.*直播') and not m('回放|录像|集锦'):return (2,)
  if tm or sc:return
  if ev and not m('全场|整场|完整版|全程'):return (5,30)
  if m('个人集锦|个人高光|个人视频|个人精彩|生涯集锦|个人.*集锦'):return (29,)
  if m('回放|录像|重播|回看|录播|直播|比赛集锦|全场集锦|赛事集锦|比赛视频'):return (30,)
  return
 if m('怎么判|什么规则|规则|赛制|怎么晋级|晋级条件|晋级方式|怎么出线|怎么算积分'):
  return (38,) if m('晋级|出线') else (39,) if m('积分') else (36,)
 if m('排名|排行榜|排第|排在第|第几名|积分榜|积分情况|多少积分|积几分|积分$|排名榜'):
  if tm or sc or m('预测|身高|身价|历史地位|射手|得分榜|助攻榜|篮板榜'):return
  return (10,11) if m('积分') and m('排名|排第|第几') else (11,) if m('积分|积几分') else (10,)
 if m('谁进的|谁进球|谁打进|进球的是谁|谁进了|进球时间|怎么进的|进球过程|谁破门|谁染红|几分钟.*进球|哪个球员进|谁罚|谁助攻|怎么打进|怎么打成|谁被罚|为什么被罚|进球球员|谁绝杀|谁得的红牌'):return (5,)
 if m('哪里比赛|在哪.*举行|比赛地点|在哪.*举办|在哪里打|在哪.*球场|场地在哪|在哪个城市|比赛场馆|在哪里比赛|主场在哪|在哪踢|在哪里举办|在哪里进行'):
  return (2,8) if tm else (8,)
 if m('球衣号码|几号球衣|穿几号|多少号球衣|几号队员'):return (51,)
 if m('首发|先发|首发名单|出场阵容') and not tm and not sc:return (4,)
 if m('球员数据|场均|命中率|得了多少分|拿了多少分|多少个篮板|个人数据|职业生涯数据|本赛季数据|生涯总得分|生涯得分|进了多少球|进了几个球|总进球|砍了多少分|得了几分|多少次助攻|个人技术统计|本赛季的?数据|数据统计|技术统计|全场数据|全场比赛数据|比赛数据'):
  return (6,) if m('vs|对阵|双方|两队|本场技术统计') else (12,)
 if m('效力过|转会经历|转会记录'):return (24,)
 if m('效力|现在哪个队|在哪个球队|在哪个队|在哪支队|哪个俱乐部|属于哪支球队|在哪个俱乐部'):return (21,)
 if m('怎么还没开始|结束了吗|打完了没|打完了吗|比赛结束了没|比赛结束没|比赛结束了吗|开始了吗|比赛取消|延期了吗'):return (3,14) if sc else (14,)
 if sc:
  if m('回顾|分析|详细|夺冠|走势|战术|如何评价|为什么'):return
  if tm or m('最近|近[一二三四五六七八九十0-9]|上次|上一次|上场|上一场|上轮|上一轮|交手|交锋|历史|各场|所有|全部|几场|每场|最近|今天.*都|今日nba|今天nba|昨日nba|昨天nba|今天的nba|今天的比赛结果|昨天的比赛结果|昨晚的比赛结果'):return (2,3)
  return (3,)
 if tm and not m('退役|转会|受伤|复出|加盟|上场了吗|成立|结束|重播|签约|抽签|生日|决出|上市|放假|进球|完赛|闭幕|颁奖|开始的$|公布'):return (2,)
 if m('身高|体重|多高|几岁|年龄|出生|国籍|个人资料|哪国人|多大了|个人简介'):return (40,)
 if m('成立时间|哪年成立|哪一年成立'):return (47,)
 if m('球队队徽|队徽图片'):return (43,)
 if m('战术分析|战术特点|战术安排|打法分析'):return (64,)
 if m('最新消息|最新新闻'):return (52,)
 if m('赛后采访|专访'):return (53,)
 if m('职业生涯荣誉|个人荣誉|几个总冠军戒指|生涯荣誉'):return (25,)
 if m('世界纪录|历史纪录'):return (27,)
 if m('转会费|转会到|转会历史'):return (24,)
 if m('伤情|伤病情况|受伤情况'):return (54,)
 if m('球场容量|能容纳多少人'):return (9,)
 if m('比赛看点|什么看点|有哪些看点'):return (59,)
 if m('赛前前瞻|比赛前瞻'):return (57,)
def norm(q):return ''.join(c for c in unicodedata.normalize('NFKC',q).lower() if c.isalnum())
names='曼联 曼城 阿森纳 切尔西 利物浦 热刺 皇马 巴萨 皇家马德里 巴塞罗那 马竞 马德里竞技 国际米兰 国米 ac米兰 拜仁 尤文 巴黎圣日耳曼 巴黎 湖人 勇士 火箭 雷霆 马刺 独行侠 开拓者 凯尔特人 太阳 骑士 掘金 快船 雄鹿 森林狼 灰熊 活塞 奇才 公牛 爵士 黄蜂 篮网 老鹰 热火 猛龙 步行者 尼克斯 鹈鹕 魔术 国王 76人 中国 日本 韩国 美国 巴西 西班牙 法国 德国 葡萄牙 阿根廷 澳大利亚 英格兰 意大利 孙颖莎 王楚钦 王曼昱 樊振东 林诗栋 蒯曼 陈熠 王艺迪 张本智和 马龙 林高远 赵心童 丁俊晖 詹姆斯 库里 东契奇 约基奇 杜兰特 哈登 杨瀚森 文班亚马 梅西 c罗 姆巴佩 哈兰德'.split()
rx=re.compile('|'.join(sorted(names,key=len,reverse=True)))
def tpl(q):
 s=re.sub('今天|明天|昨天|昨日|明日|今晚|昨晚|今日|现在|最新|目前|本轮|本周','',norm(q))
 s=re.sub(r'[0-9一二三四五六七八九十]+','N',rx.sub('@',s))
 return s
def pool():
 rows=read(D+'原始筛选.jsonl')
 old=[x['input'] for f in glob.glob('数据/*.jsonl') for x in read(f) if 'input'in x]
 H=set(json.load(gzip.open('数据/排重.json.gz')));T=set(map(tpl,old))
 h=lambda s:hashlib.sha256(s.encode()).hexdigest()[:20]
 linked={t for r in rows for t in r['his']}
 print('history',len(linked),sum(r['history'] for r in rows))
 rng=random.Random(42);rng.shuffle(rows)
 out=[];seen=set()
 for r in rows:
  q=r['input'];s=norm(q);t=tpl(q)
  if not s or t in T or fingerprint(q) in H or t in seen or r['history'] or h(q) in linked:continue
  y=label(q.lower())
  if not y:continue
  if len(s)<6 or re.search('是吗|吗你|^现在的|^我要看直播|^我要看回放|^今天的?比赛|^看一下比赛|^在哪看|^今天比赛|^cctv|^足球比赛|^篮球比赛|^我要看比赛|帮我预约|^这|^那|^请问他|^给我看一下直播|^昨天晚上比赛|^好[，,]|^还有|^谁|^有没有直播|^打开直播|^看直播|^我想看直播|^这场|赛程.*(比分|结果).*预测|^刚|^其他|^我要预约|^预约|^体育频道|转播表|节目表|电视台|直播吧|央视频|现场直播|中央|电视直播|怎么投屏|电视|下一场什么时候开始$|提醒|^今天晚上有.*比赛吗',q):continue
  seen.add(t);out.append(dict(r,y=list(y),t=t))
 dump('池',out)
 print(len(out),collections.Counter(tuple(r['y']) for r in out))
if __name__=='__main__':pool()

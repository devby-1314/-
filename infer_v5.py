#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
zh-en-translator v5 —— 自研 GDE 架构（Grounded Dual-Engine，词库接地双引擎）
================================================================================
【发布文件（共 8 个，放同一目录即可运行）】
  1. weights_v5.json      —— 神经先验权重（自训，纯文本 b64 fp16）
  2. config_v5.json       —— 架构与运行配置
  3. tokenizer_v5.json    —— 自研 BPE 分词器（3072 基元 + 合并规则，词表 7000）
  4. lexicon_zh_v5.json   —— 大规模中英词库（CC-CEDICT 清洗，6 万条）
  5. lexicon_en_v5.json   —— 大规模英中词库（CC-CEDICT 清洗，3.9 万条）
  6. tm_v5.json           —— 翻译记忆（高频场景金句）
  7. infer_v5.py          —— 推理脚本（本文件）
  8. README_v5.md         —— 说明文档

【依赖】仅需 numpy（pip install numpy），无 torch/transformers。

【用法】
    python3 infer_v5.py --text "我有点不高兴"        # 自动识别方向（中->英）
    python3 infer_v5.py --text "How are you?"        # 自动识别方向（英->中）
    python3 infer_v5.py --dir zh2en --text "谢谢"    # 强制指定方向
    python3 infer_v5.py --text "你好" --detail       # 显示引擎命中路径
    echo "多行句子" | python3 infer_v5.py --stdin    # 批量翻译

【v5 架构要点（相对 v4.1 的升级）】
  1) 词库接地（Grounding）：内置 CC-CEDICT 清洗词库（中文 6 万条 / 英文 3.9 万条，
     较 v4.1 的 664/900 条扩大约 90/43 倍），覆盖日常词汇长尾；
     精编常用语 glossary 作为高优先级覆盖层，词库长尾兜底。
  2) 双引擎仲裁（Dual-Engine Arbiter）：
     引擎 A = 组合式翻译管线（TM -> 句式模式库 -> 词库组合式 + 语法修正）；
     引擎 B = 神经先验（Transformer encoder-decoder，beam-4 + 词库引导偏置）。
     乱码硬门控对两路输出统一把关：n-gram 流畅度、复读检测、非词典词占比；
     门控不过则回退组合式结果，保证零乱码。
  3) 高效词库切分：中文按长度分桶最短优先冲突消解的最长匹配（O(句长)），
     英文 1~3 词组块匹配，未登录词原样保留（可读、不乱码）。
  4) 防退化解码保留：beam 候选复读/碎片屏蔽 + 词库偏置加强。
"""
import argparse, json, os, re, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
PAD, BOS, EOS, UNK, T2EN, T2ZH = 0, 1, 2, 3, 4, 5

# ---------------- 资源加载 ----------------
with open(os.path.join(HERE, 'config_v5.json'), encoding='utf-8') as f:
    CFG = json.load(f)
with open(os.path.join(HERE, 'tokenizer_v5.json'), encoding='utf-8') as f:
    TOK = json.load(f)
with open(os.path.join(HERE, 'tm_v5.json'), encoding='utf-8') as f:
    TM = json.load(f)
with open(os.path.join(HERE, 'lexicon_zh_v5.json'), encoding='utf-8') as f:
    LEX_ZH = json.load(f)['entries']
with open(os.path.join(HERE, 'lexicon_en_v5.json'), encoding='utf-8') as f:
    LEX_EN = json.load(f)['entries']

VOCAB = TOK['specials'] + TOK['base'] + TOK['merges']
VMAP = {t: i for i, t in enumerate(VOCAB)}
MERGE_RANK = {p: i for i, p in enumerate(TOK['merges'])}
BASE_SET = set(TOK['base'])

import base64
with open(os.path.join(HERE, 'weights_v5.json'), encoding='utf-8') as f:
    WJ = json.load(f)
W = {}
for name, meta in WJ['tensors'].items():
    arr = np.frombuffer(base64.b64decode(meta['b64']), dtype=np.float16)
    W[name] = arr.astype(np.float32).reshape(meta['shape'])

D = CFG['d_model']; H = CFG['n_heads']; DH = D // H
for _p in sorted({n[:-len('.q.weight')] for n in W if n.endswith('.q.weight')}):
    W[_p + '.qkv.weight'] = np.concatenate([W[_p + '.q.weight'], W[_p + '.k.weight'], W[_p + '.v.weight']], axis=0)
    W[_p + '.qkv.bias'] = np.concatenate([W[_p + '.q.bias'], W[_p + '.k.bias'], W[_p + '.v.bias']])
N_ENC = CFG['n_enc']; N_DEC = CFG['n_dec']
MAX_LEN = CFG['max_len']
SCALE = np.float32(np.sqrt(D))
BEAM = CFG.get('beam', 4)
LEN_NORM_ALPHA = 0.7
DICT_BIAS = 2.0

# ================================================================
# 精编覆盖层（高优先级）+ 大词库（长尾兜底）
# ================================================================
GLOSS_ZH = CFG.get('glossary_zh', {})   # zh -> en 精编（词组级，优先）
GLOSS_EN = CFG.get('glossary_en', {})   # en -> zh 精编（词/短语，优先）

def _lex_en_clean(e):
    """CC-CEDict 释义净化：取首选义，去 to/释义括号。"""
    g = e.get('en', '') if isinstance(e, dict) else str(e)
    g = g.split(';')[0].strip()
    g = re.sub(r'\([^()]*\)', '', g).strip()
    if g.startswith('to '):
        g = g[3:].strip()
    return g.strip(',; ')

_LEX_ZH_CLEAN = {}
for _k, _v in LEX_ZH.items():
    _g = _lex_en_clean(_v)
    if _g and re.search(r'[A-Za-z]', _g):
        _LEX_ZH_CLEAN[_k] = _g

_LEX_EN_CLEAN = {}
for _k, _v in LEX_EN.items():
    _z = _v.get('zh', '') if isinstance(_v, dict) else ''
    if _z and re.search(r'[\u4e00-\u9fff]', _z):
        _LEX_EN_CLEAN[_k] = _z

# 合并优先级：代码内精编核心词表 > config 精编覆盖层 > CC-CEDict 大词库（长尾兜底）
# （CC-CEDICT 无频次信息，纯启发式截断会漏掉高频功能词/常用词，故补精编核心层）
CURATED_ZH = {
    '我': 'I', '你': 'you', '他': 'he', '她': 'she', '它': 'it', '我们': 'we', '你们': 'you', '他们': 'they', '她们': 'they',
    '我的': 'my', '你的': 'your', '他的': 'his', '她的': 'her', '我们的': 'our', '他们的': 'their',
    '这': 'this', '那': 'that', '这些': 'these', '那些': 'those', '这里': 'here', '那里': 'there', '哪儿': 'where', '哪里': 'where',
    '谁': 'who', '什么': 'what', '为什么': 'why', '怎么': 'how', '怎么样': 'how about', '怎么这么': 'why so', '怎么这么了': 'what happened',
    '怎么了': "what's wrong", '怎么回事': "what's wrong", '为什么这么': 'why so', '什么时候': 'when', '多少': 'how much', '几个': 'how many',
    '今天': 'today', '明天': 'tomorrow', '昨天': 'yesterday', '今晚': 'tonight', '现在': 'now', '刚才': 'just now', '以后': 'later', '然后': 'then',
    '早上': 'in the morning', '中午': 'at noon', '下午': 'in the afternoon', '晚上': 'at night', '白天': 'in the daytime', '周末': 'on the weekend',
    '是': 'is', '在': 'at', '有': 'have', '没': 'not', '没有': "don't have", '不是': "is not", '不会': "can't", '不能': "can't", '不用': "needn't",
    '不': 'not', '别': "don't", '很': 'very', '非常': 'very', '太': 'too', '真的': 'really', '真': 'really', '特别': 'especially', '比较': 'relatively',
    '有点': 'a bit', '有点儿': 'a bit', '一点儿': 'a bit', '一点': 'a bit', '也': 'also', '都': 'all', '还': 'still', '再': 'again', '又': 'again',
    '已经': 'already', '一直': 'always', '总是': 'always', '常常': 'often', '经常': 'often', '有时候': 'sometimes', '从来': 'never',
    '刚': 'just', '就': 'just', '才': 'only', '只': 'only', '更': 'more', '最': 'most', '一起': 'together', '一样': 'the same',
    '和': 'and', '跟': 'with', '对': 'to', '给': 'give', '为': 'for', '因为': 'because', '所以': 'so', '但是': 'but', '可是': 'but', '如果': 'if',
    '虽然': 'although', '或者': 'or', '还是': 'or', '比如': 'for example', '关于': 'about', '大约': 'about', '差不多': 'almost', '几乎': 'almost',
    '可能': 'maybe', '应该': 'should', '必须': 'must', '会': 'can', '能': 'can', '可以': 'can', '想': 'want', '想要': 'want', '要': 'will',
    '需要': 'need', '喜欢': 'like', '爱': 'love', '讨厌': 'hate', '知道': 'know', '觉得': 'think', '认为': 'think', '希望': 'hope',
    '感觉': 'feel', '说': 'say', '讲': 'say', '告诉': 'tell', '问': 'ask', '回答': 'answer', '看见': 'see', '看到': 'see', '看': 'see',
    '听': 'listen to', '听到': 'hear', '吃': 'eat', '喝': 'drink', '买': 'buy', '卖': 'sell', '付钱': 'pay', '付': 'pay',
    '拿': 'take', '带': 'bring', '带来': 'bring', '找到': 'find', '找': 'find', '丢': 'lose', '丢了': 'is lost', '坏了': 'is broken',
    '发送': 'send', '发': 'send', '写': 'write', '读': 'read', '学习': 'study', '学': 'learn', '教': 'teach', '工作': 'work',
    '玩': 'play', '休息': 'rest', '睡觉': 'sleep', '起床': 'get up', '跑': 'run', '走路': 'walk', '走': 'go', '去': 'go to',
    '来': 'come', '到达': 'arrive', '到': 'arrive', '离开': 'leave', '回来': 'come back', '回家': 'go home', '回去': 'go back',
    '等': 'wait', '等等': 'wait a moment', '停': 'stop', '开始': 'start', '完成': 'finish', '结束': 'end', '打开': 'open', '关上': 'close',
    '关': 'close', '开': 'open', '转': 'turn', '帮助': 'help', '帮忙': 'help', '谢谢': 'thank you', '感谢': 'thank',
    '请': 'please', '对不起': "I'm sorry", '抱歉': "I'm sorry", '没关系': "it's okay", '不客气': "you're welcome", '欢迎': 'welcome',
    '你好': 'hello', '您好': 'hello', '再见': 'goodbye', '拜拜': 'bye', '晚安': 'good night', '早安': 'good morning', '早上好': 'good morning',
    '好的': 'okay', '好吧': 'okay', '当然': 'of course', '是的': 'yes', '嗯': 'yes', '对呀': 'yes',
    '天气': 'weather', '下雨': 'raining', '下雪': 'snowing', '刮风': 'windy', '阴天': 'overcast', '多云': 'cloudy', '晴天': 'sunny',
    '下雨了': 'it is raining', '下雪了': 'it is snowing', '刮风了': 'it is windy', '打雷': 'thunder', '有雾': 'foggy',
    '下大雨': 'raining heavily', '下大雪': 'snowing heavily', '大雨': 'heavy rain', '大雪': 'heavy snow', '小雨': 'light rain', '太阳': 'sun',
    '月亮': 'moon', '星星': 'star', '天空': 'sky', '雨': 'rain', '雪': 'snow', '风': 'wind', '云': 'cloud', '雾': 'fog',
    '水': 'water', '茶': 'tea', '咖啡': 'coffee', '牛奶': 'milk', '果汁': 'juice', '啤酒': 'beer', '酒': 'wine',
    '饭': 'meal', '米饭': 'rice', '面条': 'noodles', '面包': 'bread', '鸡蛋': 'egg', '肉': 'meat', '鱼': 'fish', '鸡肉': 'chicken',
    '牛肉': 'beef', '猪肉': 'pork', '菜': 'dish', '蔬菜': 'vegetable', '水果': 'fruit', '苹果': 'apple', '香蕉': 'banana',
    '橙子': 'orange', '葡萄': 'grape', '西瓜': 'watermelon', '汤': 'soup', '糖': 'sugar', '盐': 'salt', '醋': 'vinegar',
    '菜单': 'menu', '早饭': 'breakfast', '午饭': 'lunch', '晚饭': 'dinner', '早餐': 'breakfast', '午餐': 'lunch', '晚餐': 'dinner',
    '好吃': 'tasty', '好吃极了': 'delicious', '难吃': 'bad-tasting', '甜': 'sweet', '酸': 'sour', '苦': 'bitter', '辣': 'spicy', '咸': 'salty',
    '家': 'home', '家里': 'at home', '房子': 'house', '房间': 'room', '学校': 'school', '教室': 'classroom', '办公室': 'office',
    '公司': 'company', '医院': 'hospital', '银行': 'bank', '商店': 'shop', '超市': 'supermarket', '市场': 'market', '餐馆': 'restaurant',
    '饭店': 'restaurant', '酒店': 'hotel', '车站': 'station', '机场': 'airport', '火车站': 'train station', '汽车站': 'bus station',
    '火车': 'train', '公交车': 'bus', '汽车': 'car', '出租车': 'taxi', '飞机': 'plane', '地铁': 'subway', '自行车': 'bike',
    '马路': 'road', '路': 'road', '街道': 'street', '公园': 'park', '图书馆': 'library', '电影院': 'cinema',
    '钱': 'money', '价格': 'price', '多少钱': 'how much', '东西': 'thing', '事情': 'thing', '事': 'matter', '问题': 'problem',
    '答案': 'answer', '办法': 'way', '方法': 'method', '主意': 'idea', '消息': 'news', '电话': 'phone', '手机': 'mobile phone',
    '电脑': 'computer', '网络': 'internet', '电视': 'TV', '电影': 'movie', '音乐': 'music', '歌曲': 'song', '游戏': 'game',
    '书': 'book', '报纸': 'newspaper', '照片': 'photo', '图片': 'picture', '邮件': 'email', '礼物': 'gift',
    '朋友': 'friend', '家人': 'family', '家庭': 'family', '同学': 'classmate', '同事': 'colleague', '老师': 'teacher',
    '学生': 'student', '医生': 'doctor', '护士': 'nurse', '警察': 'police', '司机': 'driver', '老板': 'boss', '客户': 'client',
    '顾客': 'customer', '客人': 'guest', '服务员': 'waiter', '爸爸': 'dad', '妈妈': 'mom', '哥哥': 'older brother',
    '姐姐': 'older sister', '弟弟': 'younger brother', '妹妹': 'younger sister', '爷爷': 'grandpa', '奶奶': 'grandma',
    '外公': 'grandpa', '外婆': 'grandma', '儿子': 'son', '女儿': 'daughter', '孩子': 'child', '小孩': 'kid', '宝宝': 'baby',
    '男人': 'man', '女人': 'woman', '男孩': 'boy', '女孩': 'girl', '人': 'person', '大家': 'everyone', '别人': 'others',
    '男朋友': 'boyfriend', '女朋友': 'girlfriend', '猫': 'cat', '狗': 'dog', '小鸟': 'bird', '花': 'flower', '树': 'tree', '草': 'grass',
    '眼睛': 'eyes', '耳朵': 'ear', '嘴巴': 'mouth', '鼻子': 'nose', '头': 'head', '手': 'hand', '脚': 'foot', '脸': 'face',
    '头发': 'hair', '心': 'heart', '身体': 'body', '健康': 'health', '生病': 'sick', '感冒': 'a cold', '发烧': 'fever',
    '咳嗽': 'cough', '头疼': 'headache', '肚子疼': 'stomachache', '疼': 'pain', '痛': 'pain', '受伤': 'injured',
    '累': 'tired', '困': 'sleepy', '饿': 'hungry', '渴': 'thirsty', '饱': 'full', '舒服': 'comfortable', '不舒服': 'uncomfortable',
    '开心': 'happy', '高兴': 'happy', '快乐': 'happy', '不高兴': 'unhappy', '不开心': 'unhappy', '难过': 'sad', '伤心': 'heartbroken',
    '生气': 'angry', '担心': 'worried', '害怕': 'scared', '紧张': 'nervous', '着急': 'anxious', '失望': 'disappointed',
    '满意': 'satisfied', '兴奋': 'excited', '无聊': 'bored', '寂寞': 'lonely', '孤独': 'lonely', '骄傲': 'proud', '害羞': 'shy',
    '尴尬': 'embarrassed', '好奇': 'curious', '惊讶': 'surprised', '感动': 'touched', '放松': 'relaxed', '轻松': 'relaxed',
    '郁闷': 'blue', '烦': 'annoyed', '烦人': 'annoying', '糟糕': 'terrible', '奇怪': 'strange', '正常': 'normal', '有趣': 'interesting',
    '有意思': 'interesting', '好玩': 'fun', '好看': 'good-looking', '漂亮': 'beautiful', '美丽': 'beautiful', '美': 'beautiful',
    '帅': 'handsome', '可爱': 'cute', '丑': 'ugly', '重要': 'important', '容易': 'easy', '难': 'difficult', '困难': 'difficult',
    '简单': 'simple', '复杂': 'complicated', '大': 'big', '小': 'small', '多': 'many', '少': 'few', '高': 'tall', '矮': 'short',
    '长': 'long', '短': 'short', '宽': 'wide', '窄': 'narrow', '厚': 'thick', '薄': 'thin', '深': 'deep', '浅': 'shallow',
    '胖': 'fat', '瘦': 'thin', '快': 'fast', '慢': 'slow', '早': 'early', '晚': 'late', '新': 'new', '旧': 'old', '老': 'old',
    '年轻': 'young', '好': 'good', '坏': 'bad', '热': 'hot', '冷': 'cold', '暖和': 'warm', '凉快': 'cool', '凉': 'cool',
    '干净': 'clean', '脏': 'dirty', '亮': 'bright', '暗': 'dark', '强': 'strong', '弱': 'weak', '重': 'heavy', '轻': 'light',
    '贵': 'expensive', '便宜': 'cheap', '富': 'rich', '穷': 'poor', '安静': 'quiet', '吵': 'noisy', '拥挤': 'crowded',
    '方便': 'convenient', '远': 'far', '近': 'close', '正确': 'correct', '错误': 'wrong',
    '新鲜': 'fresh', '香': 'fragrant', '臭': 'smelly', '著名': 'famous', '危险': 'dangerous', '安全': 'safe', '聪明': 'smart',
    '认真': 'serious', '仔细': 'careful', '努力': 'hard-working', '勤劳': 'hard-working', '懒': 'lazy', '愿意': 'willing',
    '服装': 'clothes', '衣服': 'clothes', '裤子': 'pants', '鞋子': 'shoes', '帽子': 'hat', '包': 'bag', '眼镜': 'glasses',
    '桌子': 'table', '椅子': 'chair', '床': 'bed', '沙发': 'sofa', '门': 'door', '窗户': 'window', '灯': 'light', '钥匙': 'key',
    '时间': 'time', '时候': 'time', '小时': 'hour', '分钟': 'minute', '秒': 'second', '天': 'day', '周': 'week', '星期': 'week',
    '月': 'month', '年': 'year', '今年': 'this year', '去年': 'last year', '明年': 'next year', '岁': 'years old',
    '第一': 'first', '第二': 'second', '第三': 'third', '一': 'one', '两': 'two', '二': 'two', '三': 'three', '四': 'four',
    '五': 'five', '六': 'six', '七': 'seven', '八': 'eight', '九': 'nine', '十': 'ten', '百': 'hundred', '千': 'thousand',
    '万': 'ten thousand', '零': 'zero', '半': 'half', '几': 'several', '每': 'every', '其他': 'other', '别的': 'other',
    # 的/吗/呢/吧/了/着/过/啊 等虚词：切分保留，但组合时跳过（由句式规则处理领属）
    '的': '', '了': '', '吗': '', '呢': '', '吧': '', '啊': '', '呀': '', '哦': '', '嗯嗯': '', '着': '', '过': '',
    '个': '', '件': '', '位': '', '条': '', '张': '', '本': '', '支': '', '只': '', '双': '', '场': '', '杯': '', '碗': '',
    '盘': '', '顿': '', '趟': '', '次': '', '遍': '', '句': '', '道': '', '块': '', '辆': '', '台': '', '部': '',
    '正在': 'is', '被': 'by', '把': '', '使': 'make', '让': 'let', '请让我': 'please let me',
    # 程度副词+形容词高频组合（避免切分把 Adj 拆散）
    '很好吃': 'very tasty', '真好吃': 'really tasty', '太好吃': 'so tasty', '好好吃': 'so tasty',
    '好大': 'so big', '很大': 'very big', '真大': 'really big', '太大': 'too big', '特大': 'extra large',
    '好累': 'so tired', '很累': 'very tired', '太累': 'too tired', '很好': 'very good', '不太好': 'not very good',
    '太好了': 'great', '好美': 'so beautiful', '很美': 'very beautiful', '真美': 'really beautiful',
    '很忙': 'busy', '太忙': 'too busy', '很高兴': 'very happy', '非常高兴': 'very happy', '很生气': 'very angry',
    '很伤心': 'very sad', '很难过': 'very sad', '很担心': 'very worried', '很害怕': 'very scared', '很紧张': 'very nervous',
    '很无聊': 'so boring', '很有趣': 'very interesting', '很难': 'hard', '太简单': 'too simple', '很容易': 'easy',
    '很干净': 'very clean', '很贵': 'expensive', '太贵': 'too expensive', '很便宜': 'cheap', '很快': 'fast',
    '太慢': 'too slow', '很多': 'a lot', '很多很多': 'a lot', '太少': 'too few', '太多': 'too many',
    '很热': 'very hot', '太热': 'too hot', '很冷': 'very cold', '太冷': 'too cold', '很重': 'heavy', '太重': 'too heavy',
    '很远': 'far', '很近': 'near', '很难吃': 'bad-tasting', '很有意思': 'very interesting', '很好玩': 'fun',
    '很好看': 'good-looking', '非常好吃': 'delicious', '非常累': 'very tired', '非常忙': 'very busy',
    '一切': 'everything', '都会': 'will all', '好起来': 'get better', '好起来的': 'get better', '慢慢来': 'take your time',
    '加油': "keep it up", '没问题': 'no problem', '没关系了': "it's okay",
}
CURATED_EN = {
    'i': '我', 'me': '我', 'you': '你', 'he': '他', 'she': '她', 'it': '它', 'we': '我们', 'they': '他们', 'them': '他们',
    'him': '他', 'her': '她', 'my': '我的', 'your': '你的', 'his': '他的', 'our': '我们的', 'their': '他们的',
    'this': '这个', 'that': '那个', 'these': '这些', 'those': '那些', 'here': '这里', 'there': '那里', 'everywhere': '到处',
    'what': '什么', 'who': '谁', 'where': '哪里', 'when': '什么时候', 'why': '为什么', 'how': '怎么', 'which': '哪个',
    'yes': '是的', 'no': '不', 'not': '不', 'and': '和', 'or': '或者', 'but': '但是', 'because': '因为', 'so': '所以',
    'if': '如果', 'when': '当', 'very': '很', 'really': '真的', 'too': '太', 'also': '也', 'again': '又', 'already': '已经',
    'still': '还', 'just': '刚', 'now': '现在', 'today': '今天', 'tomorrow': '明天', 'yesterday': '昨天', 'tonight': '今晚',
    'morning': '早上', 'afternoon': '下午', 'evening': '晚上', 'night': '晚上', 'noon': '中午', 'week': '星期', 'month': '月',
    'year': '年', 'day': '天', 'hour': '小时', 'minute': '分钟', 'time': '时间',
    'is': '是', 'am': '是', 'are': '是', 'was': '是', 'were': '是', 'be': '是', 'been': '是', 'being': '是',
    'do': '做', 'does': '做', 'did': '做', 'have': '有', 'has': '有', 'had': '有', 'will': '会', 'would': '会',
    'can': '能', 'could': '能', 'should': '应该', 'must': '必须', 'may': '可以', 'might': '可能', 'need': '需要',
    'want': '想要', 'like': '喜欢', 'love': '爱', 'hate': '讨厌', 'know': '知道', 'think': '觉得', 'feel': '感觉',
    'see': '看见', 'look': '看', 'watch': '看', 'listen': '听', 'hear': '听到', 'sound': '听起来', 'say': '说',
    'tell': '告诉', 'speak': '说', 'talk': '说话', 'ask': '问', 'answer': '回答', 'eat': '吃', 'drink': '喝',
    'buy': '买', 'sell': '卖', 'pay': '付钱', 'give': '给', 'take': '拿', 'bring': '带来', 'get': '得到', 'got': '得到',
    'find': '找到', 'found': '找到', 'lose': '丢失', 'lost': '丢了', 'break': '打破', 'broke': '坏了', 'broken': '坏了',
    'send': '发送', 'write': '写', 'read': '读', 'study': '学习', 'learn': '学会', 'learned': '学会了', 'teach': '教',
    'work': '工作', 'play': '玩', 'rest': '休息', 'sleep': '睡觉', 'wake': '醒', 'run': '跑', 'walk': '走', 'drive': '开车',
    'go': '去', 'went': '去了', 'come': '来', 'came': '来了', 'arrive': '到达', 'leave': '离开', 'return': '回来',
    'wait': '等', 'stop': '停', 'start': '开始', 'begin': '开始', 'began': '开始了', 'finish': '完成', 'open': '打开',
    'close': '关上', 'turn': '转', 'help': '帮助', 'helped': '帮助了', 'call': '打电话', 'meet': '见面', 'met': '见面了',
    'visit': '拜访', 'travel': '旅行', 'move': '搬', 'change': '改变', 'use': '用', 'try': '尝试', 'tried': '尝试了',
    'put': '放', 'keep': '保持', 'remember': '记得', 'forget': '忘记', 'understand': '明白', 'miss': '想念', 'hope': '希望',
    'missed': '错过', 'missed the train': '错过火车',
    'wish': '希望', 'thank': '谢谢', 'thanks': '谢谢你', 'please': '请', 'sorry': '对不起', 'welcome': '欢迎',
    'hello': '你好', 'hi': '你好', 'goodbye': '再见', 'bye': '再见', 'okay': '好的', 'ok': '好的', 'fine': '不错',
    'good': '好', 'bad': '坏', 'great': '很好', 'nice': '很好', 'wonderful': '太好', 'awful': '糟糕', 'terrible': '太糟了',
    'big': '大', 'small': '小', 'hot': '热', 'cold': '冷', 'warm': '暖和', 'cool': '凉快', 'new': '新', 'old': '旧',
    'young': '年轻', 'long': '长', 'short': '短', 'tall': '高', 'fast': '快', 'slow': '慢', 'early': '早', 'late': '晚',
    'happy': '开心', 'unhappy': '不高兴', 'sad': '难过', 'angry': '生气', 'mad': '生气', 'tired': '累', 'sleepy': '困',
    'hungry': '饿', 'thirsty': '渴', 'full': '饱', 'sick': '不舒服', 'ill': '生病', 'healthy': '健康', 'hurt': '疼',
    'pain': '疼', 'painful': '疼', 'headache': '头疼', 'fever': '发烧', 'cough': '咳嗽', 'dizzy': '头晕', 'uncomfortable': '不舒服',
    'beautiful': '漂亮', 'pretty': '好看', 'cute': '可爱', 'handsome': '帅', 'ugly': '丑', 'delicious': '好吃', 'tasty': '好吃',
    'expensive': '贵', 'cheap': '便宜', 'easy': '容易', 'difficult': '难', 'hard': '难', 'important': '重要',
    'interesting': '有趣', 'boring': '无聊', 'strange': '奇怪', 'weird': '奇怪', 'busy': '忙', 'free': '有空',
    'far': '远', 'near': '近', 'close': '近', 'right': '对', 'wrong': '错', 'true': '真', 'real': '真', 'clean': '干净',
    'dirty': '脏', 'quiet': '安静', 'noisy': '吵', 'crowded': '拥挤', 'convenient': '方便', 'heavy': '大', 'light': '轻',
    'strong': '强', 'weak': '弱', 'dark': '暗', 'bright': '亮', 'fresh': '新鲜', 'sweet': '甜', 'sour': '酸', 'bitter': '苦',
    'spicy': '辣', 'salty': '咸', 'worried': '担心', 'scared': '害怕', 'afraid': '害怕', 'nervous': '紧张',
    'anxious': '着急', 'disappointed': '失望', 'satisfied': '满意', 'excited': '兴奋', 'bored': '无聊', 'lonely': '孤单',
    'proud': '骄傲', 'shy': '害羞', 'embarrassed': '尴尬', 'curious': '好奇', 'surprised': '惊讶', 'shocked': '震惊',
    'upset': '心烦', 'annoyed': '烦', 'relaxed': '放松', 'ready': '准备好', 'done': '完成', 'wet': '湿', 'dry': '干',
    'weather': '天气', 'rain': '雨', 'raining': '下雨', 'rainy': '下雨', 'snow': '雪', 'snowing': '下雪', 'wind': '风',
    'windy': '刮风', 'cloudy': '多云', 'sunny': '晴天', 'sky': '天空', 'sun': '太阳', 'moon': '月亮', 'star': '星星',
    'water': '水', 'tea': '茶', 'coffee': '咖啡', 'milk': '牛奶', 'juice': '果汁', 'food': '食物', 'rice': '米饭',
    'noodles': '面条', 'bread': '面包', 'egg': '鸡蛋', 'meat': '肉', 'fish': '鱼', 'chicken': '鸡肉', 'beef': '牛肉',
    'vegetable': '蔬菜', 'fruit': '水果', 'apple': '苹果', 'banana': '香蕉', 'orange': '橙子', 'soup': '汤',
    'sugar': '糖', 'salt': '盐', 'menu': '菜单', 'meal': '饭', 'breakfast': '早饭', 'lunch': '午饭', 'dinner': '晚饭',
    'home': '家', 'house': '房子', 'room': '房间', 'school': '学校', 'office': '办公室', 'company': '公司',
    'hospital': '医院', 'bank': '银行', 'shop': '商店', 'store': '商店', 'supermarket': '超市', 'market': '市场',
    'restaurant': '餐馆', 'hotel': '酒店', 'station': '车站', 'airport': '机场', 'train': '火车', 'bus': '公交车',
    'car': '汽车', 'taxi': '出租车', 'plane': '飞机', 'subway': '地铁', 'bike': '自行车', 'road': '路', 'street': '街道',
    'park': '公园', 'library': '图书馆', 'cinema': '电影院', 'money': '钱', 'price': '价格', 'thing': '东西',
    'phone': '电话', 'telephone': '电话', 'computer': '电脑', 'internet': '网络', 'tv': '电视', 'movie': '电影',
    'music': '音乐', 'song': '歌', 'game': '游戏', 'book': '书', 'newspaper': '报纸', 'photo': '照片', 'picture': '图片',
    'email': '邮件', 'gift': '礼物', 'problem': '问题', 'question': '问题', 'answer': '答案', 'way': '方法',
    'idea': '主意', 'news': '消息', 'friend': '朋友', 'family': '家人', 'people': '人', 'person': '人', 'man': '男人',
    'woman': '女人', 'boy': '男孩', 'girl': '女孩', 'child': '孩子', 'kid': '小孩', 'baby': '宝宝', 'student': '学生',
    'teacher': '老师', 'doctor': '医生', 'nurse': '护士', 'police': '警察', 'driver': '司机', 'boss': '老板',
    'customer': '顾客', 'waiter': '服务员', 'dad': '爸爸', 'father': '爸爸', 'mom': '妈妈', 'mother': '妈妈',
    'brother': '哥哥', 'sister': '姐姐', 'grandma': '奶奶', 'grandpa': '爷爷', 'son': '儿子', 'daughter': '女儿',
    'parents': '父母', 'boyfriend': '男朋友', 'girlfriend': '女朋友', 'cat': '猫', 'dog': '狗', 'bird': '鸟',
    'flower': '花', 'tree': '树', 'eye': '眼睛', 'ear': '耳朵', 'mouth': '嘴巴', 'nose': '鼻子', 'head': '头',
    'hand': '手', 'foot': '脚', 'face': '脸', 'hair': '头发', 'heart': '心', 'body': '身体', 'health': '健康',
    'clothes': '衣服', 'pants': '裤子', 'shoes': '鞋子', 'hat': '帽子', 'bag': '包', 'glasses': '眼镜',
    'table': '桌子', 'chair': '椅子', 'bed': '床', 'sofa': '沙发', 'door': '门', 'window': '窗户', 'light': '灯',
    'key': '钥匙', 'one': '一', 'two': '二', 'three': '三', 'four': '四', 'five': '五', 'six': '六', 'seven': '七',
    'eight': '八', 'nine': '九', 'ten': '十', 'hundred': '百', 'thousand': '千', 'first': '第一', 'second': '第二',
    'all': '都', 'some': '一些', 'many': '很多', 'much': '很多', 'few': '很少', 'more': '更多', 'most': '最多',
    'little': '一点', 'bit': '一点', 'about': '关于', 'with': '和', 'without': '没有', 'from': '从', 'to': '到',
    'in': '在', 'on': '在', 'at': '在', 'for': '为了', 'of': '的', 'by': '被', 'outside': '外面', 'inside': '里面',
    'up': '起来', 'down': '下来', 'over': '结束', 'again': '再', 'back': '回', 'away': '离开', 'off': '关',
    'go home': '回家', 'go to': '去', 'chinese': '中文', 'mandarin': '中文', 'ticket': '票', 'learning': '学',
    'the last one': '最后一个', 'this morning': '今天早上', 'this afternoon': '今天下午', 'tonight': '今晚',
    'every day': '每天', 'right now': '现在', 'of course': '当然',
    'a': '', 'an': '', 'the': '',
}

ZH2EN_GLOSS = dict(_LEX_ZH_CLEAN)
ZH2EN_GLOSS.update(GLOSS_ZH)
ZH2EN_GLOSS.update(CURATED_ZH)
EN2ZH_GLOSS = dict(_LEX_EN_CLEAN)
EN2ZH_GLOSS.update(GLOSS_EN)
EN2ZH_GLOSS.update(CURATED_EN)

# 中文最长匹配索引：按词长分桶（O(句长 * 最大词长)）
_ZH_LEX_BY_LEN = {}
for _k in ZH2EN_GLOSS:
    _ZH_LEX_BY_LEN.setdefault(len(_k), set()).add(_k)
_ZH_LEX_MAXLEN = max(_ZH_LEX_BY_LEN) if _ZH_LEX_BY_LEN else 0

# 英文组块索引：1~3 词键集合
_EN_LEX_KEYS = set(EN2ZH_GLOSS.keys())

# ================================================================
# tokenizer（纯 python BPE，与 v4.1 同源自研词表）
# ================================================================
def char_split(text, is_zh):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    if not is_zh:
        text = text.lower()
    return text.replace(' ', '▁')

def bpe_encode(text, is_zh):
    chars = [c if c in BASE_SET else '<unk>' for c in char_split(text, is_zh)]
    while len(chars) > 1:
        best_i, best_r = -1, None
        for i in range(len(chars) - 1):
            r = MERGE_RANK.get(chars[i] + chars[i + 1])
            if r is not None and (best_r is None or r < best_r):
                best_r, best_i = r, i
        if best_i < 0:
            break
        chars[best_i:best_i + 2] = [chars[best_i] + chars[best_i + 1]]
    return [VMAP.get(t, 3) for t in chars]

def encode(text, direction):
    tag = T2EN if direction == 'zh2en' else T2ZH
    ids = [tag] + bpe_encode(text, direction == 'zh2en') + [EOS]
    return ids[:MAX_LEN + 2]

def decode(ids):
    toks = []
    for i in ids:
        if i == EOS: break
        if i in (PAD, BOS, UNK, T2EN, T2ZH): continue
        toks.append(VOCAB[i])
    return ''.join(toks).replace('▁', ' ').strip()

def detect(text):
    cjk = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    return 'zh2en' if cjk >= max(1, len(text.strip()) * 0.2) else 'en2zh'

_ZH_NO_REDUP = set('在是了的我不你他她它们很也都就还会有说和跟对被把这那上下中里去来没又再才只但而或让吧呢吗啊的')

# ---------------- 规范化与 TM 快路 ----------------
_ZH_PUNCT = '，。！？、；：\u201c\u201d\u2018\u2019《》（）,.!?;:~\'"()<>…·—'
def _norm_zh(t):
    return re.sub('[\\s' + ''.join('\\' + c if c in '\\^]-[' else c for c in _ZH_PUNCT) + ']', '', t.strip()).lower()

def _norm_en(t):
    # v5.1：去除句内标点（逗号等），使带逗号的长句也能命中 TM 键
    return re.sub(r'[\s,.!?;:]+', ' ', t.strip().lower()).strip(' .').strip()

_TM_EN_ALIAS = None
def _tm_en_alias():
    """v5.1：按新归一化规则给 en2zh TM 建别名索引，兼容旧键含标点的情况。"""
    global _TM_EN_ALIAS
    if _TM_EN_ALIAS is None:
        _TM_EN_ALIAS = {_norm_en(k): v for k, v in TM.get('en2zh', {}).items()}
    return _TM_EN_ALIAS

def tm_lookup(text, direction):
    key = _norm_zh(text) if direction == 'zh2en' else _norm_en(text)
    table = TM.get(direction, {})
    if key in table:
        return table[key]
    if direction == 'en2zh' and key in _tm_en_alias():
        return _tm_en_alias()[key]
    stripped = re.sub(r'^(请问|麻烦(你|问一下)|不好意思[，,]?|打扰(一下|了)[，,]?)', '', key)
    if stripped != key and stripped in table:
        return table[stripped]
    return None

def _norm_tr(tr, direction):
    if isinstance(tr, list):
        tr = tr[0] if tr else None
    if not isinstance(tr, str):
        return None
    tr = re.split(r'[；;]', tr)[0].strip().strip('（(）)')
    if not tr or tr in {'.', '、', '…'}:
        return None
    if direction == 'en2zh' and not re.search(r'[\u4e00-\u9fff]', tr):
        return None
    if direction == 'zh2en' and not re.search(r'[a-zA-Z]', tr):
        return None
    return tr

def _dict_hits(text, direction):
    """词库命中（用于神经解码偏置）：v5 直接查大词库。"""
    hits = []
    if direction == 'en2zh':
        low = ' ' + re.sub(r'\s+', ' ', text.lower()).strip() + ' '
        toks = re.findall(r"[a-z']+", low)
        # 1~3 词组块（长短优先）
        used = [False] * len(toks)
        i = 0
        while i < len(toks):
            matched = None
            for size in (3, 2, 1):
                if i + size <= len(toks):
                    key = ' '.join(toks[i:i + size])
                    z = EN2ZH_GLOSS.get(key)
                    if z:
                        matched = (key, z, size)
                        break
            if matched:
                hits.append((matched[0], matched[1]))
                i += matched[2]
            else:
                i += 1
    else:
        t = re.sub(r'\s+', ' ', text).strip()
        i = 0
        while i < len(t):
            matched = None
            for L in range(min(_ZH_LEX_MAXLEN, len(t) - i), 1, -1):
                k = t[i:i + L]
                if k in ZH2EN_GLOSS and len(k) >= 2:
                    matched = (k, ZH2EN_GLOSS[k], L)
                    break
            if matched:
                hits.append(matched[0:2])
                i += matched[2]
            else:
                i += 1
    return hits

def _term_bias_ids(hits, direction):
    out = []
    for term, tr in hits:
        tgt = bpe_encode(tr, direction == 'en2zh')
        if tgt:
            out.append((term, tgt))
    return out

# ================================================================
# 组合式翻译引擎（模式库 + 词库切分 + 语法修正）
# ================================================================
EN_ADJ = set(('happy unhappy sad angry nervous nervous worried scared surprised disappointed satisfied excited bored '
              'tired sleepy uncomfortable unwell painful lonely proud shy embarrassed curious annoyed lucky unlucky '
              'hungry thirsty full busy free hot cold warm cool dry wet clean dirty bright dark big small new old young '
              'long short tall fat thin fast slow early late good bad beautiful good-looking handsome cute ugly important '
              'easy difficult hard interesting boring strange normal great excellent pretty nice tasty delicious terrible '
              'sweet sour bitter salty fresh expensive cheap rich poor quiet noisy crowded convenient inconvenient far '
              'close right wrong healthy fine well okay dizzy simple serious smart dangerous fun ready done sick ill '
              'comfortable relaxed generous honest polite rude heavy light strong weak real fake famous glad willing '
              'troubled upset moody pleasant enjoyable awful horrible').split())
EN_FUNC = set(('a an the to of for in on at from with without and or but if because so not no yes very really too more '
               'most many much few some any all every is am are was were be been do does did have has had will would can '
               'could should must need it this that these those i you he she we they my your his her our their here there '
               'who what when where why how now today tomorrow yesterday still also just again already always often '
               'sometimes never only about please thanks thank welcome sorry hello hi okay oh well me him them us let\'s '
               'don\'t bit little kind lot get got go come went came make take give find send bring put keep turn help '
               'eat drink buy pay sleep rest work study read write listen watch speak say talk know think want like love '
               'miss hope feel see look wait stop start open close call live play run walk drive travel visit need').split())
BE_MAP = {'I': 'am', 'you': 'are', 'he': 'is', 'she': 'is', 'it': 'is', 'we': 'are', 'they': 'are',
          'this': 'is', 'that': 'is', 'there': 'is', 'who': 'is', 'everyone': 'is'}
PLACES_THE = set('park school hospital airport station market supermarket restaurant hotel library cinema bank office store museum beach mall university university'.split())
WEATHER_ZH = set('下雨 下雨了 下雪 下雪了 下大雨 下大雨了 下大雪 下大雪了 刮风 刮风了 阴天 多云 晴 天晴 有雾 打雷 打雷了'.split())
_ING_MAP = {'study': 'studying', 'learn': 'learning', 'work': 'working', 'eat': 'eating', 'read': 'reading',
            'sleep': 'sleeping', 'watch': 'watching', 'play': 'playing', 'rest': 'resting', 'run': 'running',
            'cook': 'cooking', 'write': 'writing', 'practice': 'practicing', 'wait': 'waiting', 'think': 'thinking',
            'listen': 'listening', 'walk': 'walking', 'swim': 'swimming', 'clean': 'cleaning', 'drive': 'driving',
            'shop': 'shopping', 'talk': 'talking', 'drink': 'drinking', 'buy': 'buying', 'do': 'doing',
            'have': 'having', 'make': 'making', 'prepare': 'preparing', 'review': 'reviewing',
            'have a meeting': 'having a meeting'}

def _seg_zh(text):
    """中文词库最长匹配切分（按词长分桶索引，未登录字符原样保留）。"""
    segs, i = [], 0
    n = len(text)
    while i < n:
        matched = None
        max_l = min(_ZH_LEX_MAXLEN, n - i)
        for L in range(max_l, 0, -1):
            k = text[i:i + L]
            if k in ZH2EN_GLOSS:
                matched = (k, L)
                break
        if matched is None:
            segs.append(text[i]); i += 1
        else:
            segs.append(matched[0]); i += matched[1]
    return segs

def _gloss_zh2en(text):
    words = []
    for s in _seg_zh(text):
        en = ZH2EN_GLOSS.get(s)
        if en is None:
            en = s if re.fullmatch(r'[0-9a-zA-Z%.\-]+', s) else ''
        if en:
            words.extend(en.split())
    return words

def _looks_adj(words):
    return any(w in EN_ADJ for w in (words or []))

def _looks_verb(words):
    verbs = ('like love hate know think want need have can go come eat drink buy see watch listen read write speak say '
             'tell ask find send bring take get make call help play run walk drive sleep rest work study wait stop start '
             'open close travel miss hope feel understand remember forget learn teach meet join use try pay cook wash '
             'clean visit return lose give swim dance sing thank welcome')
    return any(w in verbs.split() for w in (words or []))

def _fix_english(words, question=False, sub=False):
    out = []
    n = len(words)
    for idx, w in enumerate(words):
        if w == '':
            continue
        nxt = words[idx + 1] if idx + 1 < n else ''
        if w in BE_MAP and (nxt in EN_ADJ or nxt in ('not', 'very', 'so', 'too', 'really', 'kind', 'still', 'also', 'here', 'in', 'at', 'a', 'an')):
            out.append(w)
            if nxt != 'not' or (idx + 2 < n and words[idx + 2] in EN_ADJ):
                out.append(BE_MAP[w])
            continue
        if w.lower() == "don't" and nxt in EN_ADJ:
            out.append(w); out.append('be'); continue
        if w == 'can' and nxt in EN_ADJ:
            out.append('will'); out.append('be'); continue
        if w in ('go', 'come', 'return') and nxt and nxt not in ('to', 'home', 'there', 'here', 'back', 'out', 'in', 'on', 'away', 'shopping', 'swimming', 'late') and nxt not in (',', '.', '?', '!'):
            out.append(w); out.append('to the'); continue
        if w == 'to' and nxt in PLACES_THE:
            out.append('to'); out.append('the'); continue
        out.append(w)
    # 名词短语主语 + 表语（无动词时）自动补系动词：this dish very tasty -> this dish is very tasty
    _EN_VERBS = {'is', 'am', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'can', 'will', 'would', 'could', 'should', 'must', 'do', 'does', 'did', 'not', "don't", "doesn't", "didn't", "can't", "won't", 'look', 'looks', 'feel', 'feels', 'seem', 'seems', 'get', 'gets', 'got', 'want', 'wants', 'need', 'needs', 'like', 'likes', 'love', 'loves', 'go', 'goes', 'went', 'come', 'comes', 'came', 'eat', 'eats', 'ate', 'see', 'sees', 'saw', 'know', 'knows', 'knew', 'think', 'thinks', 'say', 'says', 'said', 'make', 'makes', 'made', 'work', 'works', 'give', 'gives', 'take', 'takes', 'find', 'finds', 'tell', 'tells', 'ask', 'asks', 'try', 'tries', 'help', 'helps', 'sleep', 'sleeps', 'play', 'plays', 'read', 'reads', 'write', 'writes', 'study', 'studies', 'watch', 'watches', 'listen', 'listens', 'speak', 'speaks', 'talk', 'talks', 'meet', 'meets', 'call', 'calls', 'buy', 'buys', 'sell', 'sells', 'wait', 'waits', 'stop', 'stops', 'start', 'starts', 'open', 'opens', 'close', 'closes', 'helped', 'called', 'played', 'watched', 'learned', 'studied', 'worked', 'lived', 'happened', 'liked', 'loved', 'wanted', 'needed', 'used', 'changed', 'moved', 'tried', 'put', 'kept', 'remember', 'forgot', 'understand', 'understands', 'hope', 'hopes', 'wished', 'bought', 'brought', 'left', 'arrived', 'returned', 'walked', 'drove', 'wrote', 'sent', 'paid', 'lost', 'broke', 'broke', 'finished', 'raining', 'snowing'}
    if not question and len(out) >= 3 and not any(w in _EN_VERBS for w in out):
        _SUBJ_BE = {'i': 'am', 'you': 'are', 'we': 'are', 'they': 'are', 'he': 'is', 'she': 'is', 'it': 'is', 'this': 'is', 'that': 'is', 'these': 'are', 'those': 'are', 'everything': 'is', 'everyone': 'is', 'what': 'is', 'who': 'is'}
        _ADVS = {'very', 'so', 'too', 'really', 'quite', 'still', 'also', 'not', 'kind', 'pretty', 'a'}
        tail = len(out) - 1
        if out[tail] in EN_ADJ and tail >= 1:
            while tail > 0 and out[tail - 1] in _ADVS:
                tail -= 1
            subj = out[0].lower()
            if tail >= 1 and out[0].lower() not in ('please',):
                be = _SUBJ_BE.get(subj, 'is')
                out = out[:tail] + [be] + out[tail:]
    cleaned = []
    for w in out:
        if w in (',', '.', '?', '!', ';') and cleaned and cleaned[-1] in (',', '.', '?', '!', ';'):
            continue
        cleaned.append(w)
    s = ' '.join(cleaned)
    s = re.sub(r'\s+([,.!?;])', r'\1', s)
    s = s.strip(' ,;')
    if not sub:
        if s:
            s = s[0].upper() + s[1:]
        if s and s[-1] not in '.!?':
            s += '?' if question else '.'
    return s

def _zh_sub(text):
    tkey = re.sub(r'[，。！？、；：“”‘’（）,.!?;:~\'"（）\s…·—]', '', text.strip()).lower()
    tmv = TM.get('zh2en', {}).get(tkey)
    if tmv:
        tmv = tmv.rstrip('.!?')
        return tmv[0].lower() + tmv[1:] if tmv else tmv
    r = _pattern_zh2en(text)
    if r:
        r = r.rstrip('.!?')
        return r[0].lower() + r[1:] if r else r
    w = _gloss_zh2en(text)
    return _fix_english(w, question=text.rstrip().endswith(('？', '?', '吗')), sub=True)

def _pattern_zh2en(text):
    """中译英句式模式库。"""
    t = text.strip()
    if not t:
        return None
    q = t.rstrip().endswith(('？', '?', '吗', '呢'))
    core = re.sub(r'[。！？.!?]+$', '', t).strip()
    # X(叫|的名字是)什么 -> What is X's name?
    m = re.match(r'^(你|您|他|她|它|我们|你们|他们|她们)?(?:叫|的名字是)什么(?:名字)?$', core)
    if m:
        who = m.group(1) or '你'
        if who == '您':
            who = '你'
        if who == '你':
            return 'What is your name?'
        return {'他': "What is his name?", '她': "What is her name?", '它': "What is its name?",
                '我们': "What are our names?", '你们': "What are your names?",
                '他们': "What are their names?", '她们': "What are their names?"}.get(who, "What is your name?")
    # X在做什么/干什么 -> What is X doing?
    m = re.match(r'^(你|他|她|他们|她们|大家)(现在|正在)?在(做什么|干什么|干嘛)', core)
    if m:
        who = m.group(1)
        if who == '大家':
            return 'What is everyone doing?'
        be = 'are' if who in ('他们', '她们') else 'is'
        en = {'你': 'you', '他': 'he', '她': 'she', '他们': 'they', '她们': 'they'}[who]
        return f'What {be} {en} doing?'
    # ---- v5.1 长句/复杂句模式库（复句连接词优先）----
    _SUBJ_EN = {'我': 'I', '我们': 'We', '你': 'You', '他': 'He', '她': 'She', '他们': 'They', '她们': 'They', '大家': 'Everyone'}
    _SUBJ_NEED = {'我': 'I need', '我们': 'We need', '你': 'You need', '他': 'He needs', '她': 'She needs', '他们': 'They need', '大家': 'Everyone needs'}
    # 因为A，(所以)B -> Because A, B.
    m = re.match(r'^因为(.+?)[，,]?(所以|因此|于是)?(.+)$', core)
    if m and m.group(1) and m.group(3):
        a = _zh_sub(m.group(1).rstrip('的')).rstrip('.!?')
        b = _zh_sub(m.group(3)).rstrip('.!?')
        if a and b:
            a = a[0].lower() + a[1:]
            return f'Because {a}, {b[0].upper() + b[1:]}.'
    # 虽然A，(但是/可是/还是)B -> Although A, B.
    m = re.match(r'^虽然(.+?)[，,]?(但是|可是|不过|但|还是|仍然|却)(.+)$', core)
    if m and m.group(1) and m.group(3):
        a = _zh_sub(m.group(1)).rstrip('.!?')
        b = _zh_sub(m.group(3)).rstrip('.!?')
        if a and b:
            a = a[0].lower() + a[1:]
            return f'Although {a}, {b[0].upper() + b[1:]}.'
    # 如果A，(就/那么/那)B -> If A, B.
    m = re.match(r'^如果(.+?)(的话)?[，,]?(那么|那就|就|那)?(.+)$', core)
    if m and m.group(1) and m.group(4):
        a = _zh_sub(m.group(1)).rstrip('.!?')
        b = _zh_sub(m.group(4)).rstrip('.!?')
        if a and b:
            a = a[0].lower() + a[1:]
            return f'If {a}, {b[0].lower() + b[1:] if b[0].isupper() and not b.split()[0] in _SUBJ_EN.values() else b}.'
    # 为了A，S需要/要/必须B -> In order to A, S must B.
    m = re.match(r'^为了(.+?)[，,]?(我|我们|你|他|她|他们|大家)?(需要|得|要|必须|应该)(.+)$', core)
    if m and m.group(1) and m.group(4):
        a = _zh_sub(m.group(1)).rstrip('.!?')
        g = _zh_sub(m.group(4)).rstrip('.!?')
        if a and g:
            gw = g.split()
            if gw and _looks_verb(gw):
                subj = _SUBJ_EN.get(m.group(2) or '我们', 'We')
                verb = {'需要': 'need to', '得': 'have to', '要': 'must', '必须': 'must', '应该': 'should'}[m.group(3)]
                return f'In order to {a}, {subj.lower()} {verb} {g}.'
    # S需要NP来/去VP -> S need NP to VP（攻克「我们需要更多时间来完成任务」类）
    m = re.match(r'^(我|我们|你|他|她|他们|大家)需要(.+?)(?:来|去|才可以|才能)(.+)$', core)
    if m and m.group(2) and m.group(3):
        g2 = _zh_sub(m.group(2)).rstrip('.!?')
        g3 = _zh_sub(m.group(3)).rstrip('.!?')
        if g2 and g3:
            gw = g3.split()
            if gw and _looks_verb(gw):
                return f'{_SUBJ_NEED[m.group(1)]} {g2} to {g3}.'
    # S需要(很)多时间/钱/帮助+VP -> S need more time to VP
    m = re.match(r'^(我|我们|你|他|她|他们)需要(更多|很多|一些)?(时间|钱|帮助|空间)(来|去)?(.+)$', core)
    if m and m.group(5):
        g5 = _zh_sub(m.group(5)).rstrip('.!?')
        if g5:
            gw = g5.split()
            if gw and _looks_verb(gw):
                nobj = {'时间': 'more time', '钱': 'more money', '帮助': 'more help', '空间': 'more space'}.get(m.group(4), 'more time')
                if m.group(3) == '一些':
                    nobj = 'some ' + m.group(4) if m.group(4) != '时间' else 'some time'
                return f'{_SUBJ_NEED[m.group(1)]} {nobj} to {g5}.'
    # A比B(更/还)adj -> A is more adj than B（从句尾锚定形容词，避免贪婪错切）
    _CMP_ADJS = ['重要', '便宜', '复杂', '简单', '有趣', '努力', '好看', '好吃', '漂亮', '容易', '困难',
                 '危险', '聪明', '方便', '整齐', '干净', '昂贵', '好', '大', '小', '多', '少', '高', '快',
                 '慢', '难', '长', '短', '强', '差', '糟', '累', '忙']
    for z in _CMP_ADJS:
        if core.endswith(z) and '比' in core[:-len(z)]:
            mm = re.match(r'^(.+?)比(.+)$', core[:-len(z)])
            if mm:
                a = _zh_sub(mm.group(1)).rstrip('.!?')
                b = _zh_sub(mm.group(2)).rstrip('.!?')
                adj = {'好': 'better', '大': 'bigger', '小': 'smaller', '多': 'more', '少': 'fewer', '高': 'taller', '快': 'faster', '慢': 'slower', '难': 'harder', '容易': 'easier', '重要': 'more important', '便宜': 'cheaper', '贵': 'more expensive', '昂贵': 'more expensive', '漂亮': 'more beautiful', '好看': 'better-looking', '好吃': 'more tasty', '长': 'longer', '短': 'shorter', '强': 'stronger', '差': 'worse', '糟': 'worse', '复杂': 'more complicated', '简单': 'simpler', '有趣': 'more interesting', '累': 'more tiring', '忙': 'busier', '努力': 'harder', '危险': 'more dangerous', '聪明': 'smarter', '方便': 'more convenient', '整齐': 'tidier', '干净': 'cleaner', '困难': 'harder'}.get(z)
                if a and b and adj:
                    return f'{a[0].upper() + a[1:]} is {adj} than {b}.'
            break
    # S(正在|在)VP -> S is V-ing（多主语进行时）
    m = re.match(r'^(我们|你|他|她|他们|大家|妈妈|爸爸|老师)(?:现在|正在|正在这儿)?在(.+)$', core)
    if m and m.group(2):
        seg = _seg_zh(m.group(2))
        if seg:
            verb = ZH2EN_GLOSS.get(seg[0], '').split()[0] if ZH2EN_GLOSS.get(seg[0], '') else ''
            rest = ' '.join(ZH2EN_GLOSS.get(s, '') for s in seg[1:]).strip()
            rest = re.sub(r'\s+', ' ', rest)
            ing = {'study': 'studying', 'learn': 'learning', 'work': 'working', 'eat': 'eating', 'read': 'reading',
                   'sleep': 'sleeping', 'watch': 'watching', 'play': 'playing', 'rest': 'resting', 'run': 'running',
                   'cook': 'cooking', 'write': 'writing', 'practice': 'practicing', 'wait': 'waiting', 'think': 'thinking',
                   'listen': 'listening', 'walk': 'walking', 'swim': 'swimming', 'clean': 'cleaning', 'drive': 'driving',
                   'shop': 'shopping', 'talk': 'talking', 'drink': 'drinking', 'buy': 'buying', 'do': 'doing',
                   'have': 'having', 'make': 'making', 'prepare': 'preparing', 'review': 'reviewing'}.get(verb)
            if ing:
                subj = _SUBJ_EN.get(m.group(1), ZH2EN_GLOSS.get(m.group(1), m.group(1)).title())
                be = 'are' if subj in ('You', 'We', 'They', 'Everyone') else 'is'
                return f'{subj} {be} {ing}' + ((' ' + rest) if rest else '') + '.'
    # S(现在/正在)在+地点+VP -> S is V-ing at/in place (now)（攻克「他现在在图书馆学习」类）
    m = re.match(r'^(我|我们|你|他|她|他们|大家)(现在|正在|今天)?在(哪里|哪儿)?(.+)$', core)
    if m and m.group(4) and m.group(3) is None:
        seg = _seg_zh(m.group(4))
        ing_v = None; v_i = -1
        for i, s in enumerate(seg):
            v0 = ZH2EN_GLOSS.get(s, '').split()
            cand = _ING_MAP.get(v0[0]) if v0 else None
            if cand:
                ing_v = cand; v_i = i; break
        if ing_v and v_i > 0:
            place_parts = [ZH2EN_GLOSS.get(s, '') for s in seg[:v_i]]
            place = ' '.join(p for p in place_parts if p and p not in ('my', 'our', 'the')).strip()
            place = re.sub(r'\s+', ' ', place)
            after = ' '.join(ZH2EN_GLOSS.get(s, '') for s in seg[v_i + 1:]).strip()
            if place:
                prep = 'at home' if place == 'home' else ('at the ' + place if place in PLACES_THE else 'in the ' + place)
                subj = _SUBJ_EN.get(m.group(1), m.group(1))
                be = 'are' if subj in ('You', 'We', 'They', 'Everyone') else 'am' if subj == 'I' else 'is'
                tw = ' now' if m.group(2) == '现在' else ''
                if after == 'thing':
                    after = 'things'
                body = f'{ing_v}{(" " + after) if after else ""} {prep}{tw}'
                return f'{subj} {be} {body}.'.replace('  ', ' ')
    m = re.match(r'^(?:外面|外边)的?(.+?)(好大|很大|真大|太大)$', core)
    if m and m.group(1):
        x = ZH2EN_GLOSS.get(m.group(1), '')
        if x:
            x0 = x.split()[0]
            if x0 in ('rain', 'snow', 'wind'):
                return f'The {x0} outside is so heavy.'
            return f'The {x0} outside is so big.'
    m = re.match(r'^(这|那)(?:场|个|件|条|块|次|趟)?(.+?)太大了?$', core)
    if m and m.group(2):
        x = ZH2EN_GLOSS.get(m.group(2), '')
        if x:
            x0 = x.split()[0]
            if x0 in ('rain', 'snow', 'wind'):
                return f'The {x0} is too heavy.'
            return f'{"This" if m.group(1) == "这" else "That"} {x0} is too big.'
    m = re.match(r'^我(?:现在|正在)?在(.+)$', core)
    if m:
        seg = _seg_zh(m.group(1))
        if seg:
            verb = ZH2EN_GLOSS.get(seg[0], '').split()[0] if ZH2EN_GLOSS.get(seg[0], '') else ''
            rest = ' '.join(ZH2EN_GLOSS.get(s, '') for s in seg[1:]).strip()
            rest = re.sub(r'\s+', ' ', rest)
            ing = {'study': 'studying', 'learn': 'learning', 'work': 'working', 'eat': 'eating', 'read': 'reading',
                   'sleep': 'sleeping', 'watch': 'watching', 'play': 'playing', 'rest': 'resting', 'run': 'running',
                   'cook': 'cooking', 'write': 'writing', 'practice': 'practicing', 'wait': 'waiting', 'think': 'thinking',
                   'listen': 'listening', 'walk': 'walking', 'swim': 'swimming', 'clean': 'cleaning', 'drive': 'driving',
                   'shop': 'shopping', 'talk': 'talking', 'drink': 'drinking', 'buy': 'buying', 'do': 'doing'}.get(verb)
            if ing:
                return 'I am ' + ing + ((' ' + rest) if rest else '') + '.'
    m = re.match(r'^(?:哪里|哪儿)(?:可以|能|怎么)?(买到|买|购买)(.+)$', core)
    if m:
        g = _zh_sub(m.group(2))
        if g:
            return 'Where can I buy ' + g.rstrip('.!?') + '?'
    m = re.match(r'^一起(.+?)(?:好吗|好不好|怎么样)?$', core)
    if m and m.group(1):
        g = _zh_sub(m.group(1))
        if g:
            return 'Shall we ' + g.rstrip('.!?') + ' together' + ('?' if q else '.')
    m = re.match(r'^我(今天|现在|最近|刚才)?有(一)?点(儿)?(.+)$', core)
    if m:
        g = _zh_sub(m.group(4))
        gw = g.rstrip('.!?').split()
        if gw and (gw[0] in EN_ADJ or (len(gw) > 1 and gw[0] in ('not', 'very') and gw[1] in EN_ADJ)):
            tail = ' today' if m.group(1) == '今天' else ''
            return ('I am a bit ' + g.rstrip('.!?') + tail + ('?' if q else '.')).replace('..', '.')
        return None
    m = re.match(r'^(我|我们|你|他|她|他们)(今天|现在|最近)?心情(不太好|不好|很好|好|不错)$', core)
    if m:
        neg = m.group(3) in ('不太好', '不好')
        subj = _SUBJ_EN[m.group(1)]
        be = {'I': 'am', 'We': 'are', 'You': 'are', 'He': 'is', 'She': 'is', 'They': 'are'}[subj]
        tw = {'今天': ' today', '现在': ' now', '最近': ' recently'}.get(m.group(2) or '', '')
        return f"{subj} {be} {'not ' if neg else ''}in a good mood{tw}."
    m = re.match(r'^外面(.+?)了?$', core)
    if m and m.group(1) in WEATHER_ZH:
        g = ZH2EN_GLOSS.get(m.group(1), '')
        return f'It is {g} outside.'
    m = re.match(r'^今天(天气)?(.+)$', core)
    if m and m.group(2) and (m.group(2) in WEATHER_ZH or m.group(2).rstrip('了') in WEATHER_ZH):
        w = m.group(2).rstrip('了')
        g = ZH2EN_GLOSS.get(w, '')
        if g:
            return f'It is {g} today.'
    m = re.match(r'^我(今天|现在|最近)?很(.+)$', core)
    if m:
        g = _zh_sub(m.group(2))
        gw = g.rstrip('.!?').split()
        if gw and gw[0] in EN_ADJ:
            tail = ' ' + {'今天': 'today', '现在': 'now', '最近': 'recently'}.get(m.group(1), '') if m.group(1) else ''
            tail = tail.strip()
            return f'I am very {gw[0]}{(" " + tail) if tail else ""}.'
        return None
    m = re.match(r'^我的?(头|肚子|腿|牙齿|牙|喉咙|嗓子|背|腰|胳膊|耳朵|眼睛|脚|手)(很|非常|有点儿|有点)?(疼|痛)$', core)
    if m:
        part = {'头': 'head', '肚子': 'stomach', '腿': 'leg', '牙': 'tooth', '牙齿': 'teeth', '喉咙': 'throat',
                '嗓子': 'throat', '背': 'back', '腰': 'waist', '胳膊': 'arm', '耳朵': 'ear', '眼睛': 'eyes',
                '脚': 'foot', '手': 'hand'}[m.group(1)]
        deg = m.group(2) or ''
        return f'My {part} hurts a lot.' if deg in ('很', '非常') else f'My {part} hurts.'
    m = re.match(r'^我(今天|刚才)?来(得)?(太)?晚了?$', core)
    if m:
        if m.group(3):
            return 'I came too late.'
        return 'I came late today.' if m.group(1) == '今天' else 'I came late.'
    m = re.match(r'^我不(.+)$', core)
    if m:
        g = _zh_sub(m.group(1))
        gw = g.rstrip('.!?').split()
        if gw and gw[0] in EN_ADJ:
            return f'I am not {gw[0]}.' if len(gw) == 1 else 'I am not ' + g.rstrip('.!?') + '.'
        if gw and (gw[0] in ('do', 'not') or _looks_verb(gw)):
            rest = g.rstrip('.!?')
            if rest.lower().startswith('not '):
                rest = rest[4:]
            return 'I do not ' + rest + '.'
        return None
    m = re.match(r'^我想(.+)$', core)
    if m:
        g = _zh_sub(m.group(1)).rstrip('.!?')
        gw = g.split()
        if gw and gw[0] in ('go', 'eat', 'drink', 'buy', 'see', 'watch', 'read', 'rest', 'sleep', 'learn', 'travel', 'try', 'visit', 'come', 'call', 'ask'):
            return 'I want to ' + g + '.'
        return 'I want ' + g + '.'
    m = re.match(r'^想(.+)$', core)
    if m:
        g = _zh_sub(m.group(1)).rstrip('.!?')
        if g:
            gw = g.split()
            if gw and gw[0] in ('go', 'eat', 'drink', 'buy', 'see', 'watch', 'read', 'rest', 'sleep', 'learn', 'travel', 'try', 'visit', 'come', 'call', 'ask'):
                return 'I want to ' + g + '.'
            return 'I want ' + g + '.'
    m = re.match(r'^我会(.+)$', core)
    if m and _looks_verb(_gloss_zh2en(m.group(1))):
        return 'I can ' + _zh_sub(m.group(1)).rstrip('.!?') + '.'
    m = re.match(r'^我不能(.+)$', core)
    if m and _looks_verb(_gloss_zh2en(m.group(1))):
        return "I can't " + _zh_sub(m.group(1)).rstrip('.!?') + '.'
    m = re.match(r'^我要(.+)$', core)
    if m and _looks_verb(_gloss_zh2en(m.group(1))):
        return 'I will ' + _zh_sub(m.group(1)).rstrip('.!?') + '.'
    m = re.match(r'^别(.+)$', core)
    if m:
        return "Don't " + _zh_sub(m.group(1)).rstrip('.!?') + '.'
    m = re.match(r'^我们(.+)吧$', core)
    if m:
        return "Let's " + _zh_sub(m.group(1)).rstrip('.!?') + '.'
    m = re.match(r'^一起(.+)吧$', core)
    if m:
        return "Let's " + _zh_sub(m.group(1)).rstrip('.!?') + ' together.'
    m = re.match(r'^(.+?)在哪里$', core)
    if m:
        return f'Where is {_zh_sub(m.group(1)).rstrip(".!?")}?'
    m = re.match(r'^(.+?)多少钱$', core)
    if m:
        return f'How much is {_zh_sub(m.group(1)).rstrip(".!?")}?'
    m = re.match(r'^(.+?)怎么样[?]?', core + ('' if core.endswith('怎么样') else ''))
    if m and m.group(1):
        return f'How about {_zh_sub(m.group(1)).rstrip(".!?")}?'
    m = re.match(r'^你会(.+)吗$', core)
    if m and _looks_verb(_gloss_zh2en(m.group(1))):
        return 'Can you ' + _zh_sub(m.group(1)).rstrip('.!?') + '?'
    m = re.match(r'^这(是|个是|里是)(.+)$', core)
    if m:
        return 'This is ' + _zh_sub(m.group(2)).rstrip('.!?') + '.'
    m = re.match(r'^(爸爸妈妈|爷爷奶奶|妈妈|爸爸|奶奶|爷爷|外婆|老板|厨师|姐姐|妹妹|哥哥|弟弟)(做的?|煮的?|买回来的?)(.+?)很(.+)$', core)
    if m:
        person = ZH2EN_GLOSS.get(m.group(1), m.group(1))
        y = _zh_sub(m.group(3)).rstrip('.!?')
        z = _gloss_zh2en(m.group(4))
        zw = ' '.join(z).rstrip('.!?') if z else ''
        if y and _looks_adj(zw.split()):
            return f"{person}'s {y} is very {zw}."
    m = re.match(r'^(这|那)(家|个|间|座)?(.+?)的(.+?)很(.+)$', core)
    if m and m.group(3) and m.group(4) and _looks_adj(_gloss_zh2en(m.group(5))):
        x = _zh_sub((m.group(1) + (m.group(2) or '') + m.group(3))).rstrip('.!?')
        y = _zh_sub(m.group(4)).rstrip('.!?')
        z = ' '.join(_gloss_zh2en(m.group(5))).rstrip('.!?')
        if _looks_adj(z.split()):
            return f'The {y} at {x} is very {z}.'
    m = re.match(r'^(我|你|他|她)的(.+?)(坏了|不见了)$', core)
    if m:
        g = _zh_sub(m.group(2)).rstrip('.!?')
        if g:
            tail = 'broken' if m.group(3) == '坏了' else 'missing'
            who = {'我': 'My', '你': 'Your', '他': 'His', '她': 'Her'}[m.group(1)]
            return f'{who} {g} is {tail}.'
    m = re.match(r'^(我|你|他|她)(今天|现在|最近|刚才)(很|非常|不太|有点儿|有点|比较|不)?(.+)$', core)
    if m:
        subj = {'我': 'I', '你': 'You', '他': 'He', '她': 'She'}[m.group(1)]
        tw = {'今天': 'today', '现在': 'now', '最近': 'recently', '刚才': 'just now'}[m.group(2)]
        deg = m.group(3) or ''
        g = _zh_sub(m.group(4)) if m.group(4) else ''
        gw = g.split()
        if gw and len(gw) <= 3 and gw[-1] in EN_ADJ:
            be = {'I': 'am', 'You': 'are', 'He': 'is', 'She': 'is'}[subj]
            dg = {'很': 'very', '非常': 'very', '不太': 'not very', '有点儿': 'a bit', '有点': 'a bit', '比较': 'relatively', '不': 'not'}.get(deg, '')
            return f'{subj} {be} {dg + " " if dg else ""}{g} {tw}.'.replace('..', '.')
    m = re.match(r'^(我|你|他|她|我们|他们)(的)?(爸爸|妈妈|哥哥|姐姐|弟弟|妹妹|爷爷|奶奶|儿子|女儿|孩子|小孩|朋友|同学|同事|老师|医生|老板|猫|狗|男朋友|女朋友)(有点|一点儿|有一点|很|非常|太|特别|比较|不)?(.+)$', core)
    if m:
        person = ZH2EN_GLOSS.get(m.group(3), m.group(3))
        person = person[0].upper() + person[1:]
        subj = ('My' if m.group(1) == '我' else 'Your' if m.group(1) == '你' else 'Our' if m.group(1) == '我们' else 'Their' if m.group(1) == '他们' else ('His' if m.group(1) == '他' else 'Her')) + ' ' + person
        be = 'are' if m.group(3) in ('朋友', '同学', '同事', '爸爸妈妈') else 'is'
        deg, rest = m.group(4) or '', m.group(5)
        g = _zh_sub(rest) if rest else ''
        gw = g.split()
        if gw and gw[0] in EN_ADJ:
            degw = {'有点': 'a bit', '一点儿': 'a bit', '有一点': 'a bit', '很': 'very', '非常': 'very', '太': 'too', '特别': 'especially', '比较': 'relatively'}.get(deg, '')
            if deg == '不':
                return f'{subj} is not {g}.'
            return f'{subj} {be} {degw + " " if degw else ""}{g}.'.replace('..', '.')
        if gw and gw[0] == 'like':
            restw = ' '.join(gw[1:]).rstrip('.')
            degw = {'很': 'really', '非常': 'really', '太': 'really', '比较': 'quite'}.get(deg, '')
            body = ('likes to ' + restw) if restw else 'likes it'
            return f'{subj} {degw + " " if degw else ""}{body}.'
        if gw and _looks_verb(gw):
            return f'{subj} can {g}.'
        return None
    m = re.match(r'^一切都会好(起来)?的?$', core)
    if m:
        return 'Everything will be fine.'
    m = re.match(r'^(.+?)离(这里|那里|那儿)(远|近)(吗)?$', core)
    if m:
        g = _zh_sub(m.group(1)).rstrip('.!?')
        if not g.startswith(('the ', 'my ', 'this ', 'that ')):
            g = 'the ' + g
        return f'Is {g} {"far" if m.group(3) == "远" else "close"} from here?'
    m = re.match(r'^我(?:(明天|今天|下午|晚上|周末|待会儿|等会儿))?(?:要|打算|想|去)(?:去)?找(.+)$', core)
    if m:
        g = _zh_sub(m.group(2)).rstrip('.!?')
        if g and re.search(r'(friend|brother|sister|mom|dad|mother|father|teacher|doctor|classmate|colleague|grandma|grandpa|daughter|son|girlfriend|boyfriend|him|her)$', g):
            tw = {'明天': 'tomorrow', '今天': 'today', '下午': 'this afternoon', '晚上': 'tonight',
                  '周末': 'on the weekend', '待会儿': 'later', '等会儿': 'later'}.get(m.group(1), '')
            return 'I am going to see ' + g + ((' ' + tw) if tw else '') + '.'
    m = re.match(r'^今天是(.+)$', core)
    if m:
        g = _zh_sub(m.group(1)).rstrip('.!?')
        if g:
            return 'Today is ' + g + '.'
    m = re.match(r'^(今天|明天|昨天)(.+)$', core)
    if m and m.group(2) and not _pattern_zh2en(m.group(2)):
        g = _zh_sub(m.group(2)).rstrip('.!?')
        return f'{g} {ZH2EN_GLOSS.get(m.group(1), m.group(1))}.'.replace('..', '.')
    return None

def pipeline_zh2en(text):
    t = text.strip()
    if not t:
        return ''
    q = t.rstrip().endswith(('？', '?', '吗', '呢'))
    clauses = [c for c in re.split(r'[，,。；;]', t) if c.strip()]
    if len(clauses) > 1:
        parts = []
        for c in clauses:
            cq = c.strip().endswith(('？', '?', '吗', '呢'))
            r = _zh_sub(c.strip()) or ''
            p = _fix_english(r.split(), question=cq, sub=True) if r else ''
            if p and p[0].islower():
                p = p[0].upper() + p[1:]
            parts.append(p)
        parts = [p for p in parts if p]
        if parts:
            s = ', '.join(parts)
            s = s[0].upper() + s[1:] if s else s
            if s and s[-1] not in '.!?':
                s += '?' if q else '.'
            return s
    r = _pattern_zh2en(t)
    if r:
        return r
    words = _gloss_zh2en(re.sub(r'[。！？]+$', '', t))
    return _fix_english(words, question=q)

# ---------------- 英译中组合式引擎 ----------------
_CONTRACTIONS = {"i'm": 'i am', "don't": 'do not', "doesn't": 'does not', "didn't": 'did not',
                 "can't": 'can not', "cannot": 'can not', "won't": 'will not', "isn't": 'is not',
                 "aren't": 'are not', "wasn't": 'was not', "weren't": 'were not', "it's": 'it is',
                 "that's": 'that is', "what's": 'what is', "there's": 'there is', "he's": 'he is',
                 "she's": 'she is', "we're": 'we are', "you're": 'you are', "i've": 'i have',
                 "you've": 'you have', "we've": 'we have', "let's": 'let us', "i'll": 'i will',
                 "you'll": 'you will', "we'll": 'we will', "i'd": 'i would', "haven't": 'have not',
                 "hasn't": 'has not', "hadn't": 'had not', "couldn't": 'could not', "shouldn't": 'should not',
                 "wouldn't": 'would not', "ain't": 'is not'}

def _tok_en(text):
    low = text.lower()
    for k, v in _CONTRACTIONS.items():
        low = low.replace(k, v)
    low = low.replace('’', "'")
    return re.findall(r"[a-z0-9]+|[,.!?;]", low)

def _seg_en(tokens):
    segs, i = [], 0
    n = len(tokens)
    while i < n:
        matched = None
        for size in (3, 2):
            if i + size <= n:
                key = ' '.join(tokens[i:i + size])
                if key in EN2ZH_GLOSS:
                    matched = (key, EN2ZH_GLOSS[key], size)
                    break
        if matched is None:
            t = tokens[i]
            if t in EN2ZH_GLOSS:
                matched = (t, EN2ZH_GLOSS[t], 1)
            elif re.fullmatch(r'[0-9]+', t):
                matched = (t, t, 1)
            elif t in (',', '.', '?', '!', ';'):
                matched = (t, {'?': '？', '!': '！', ',': '，', '.': '。', ';': '；'}[t], 1)
            else:
                # 英文复数/变体还原（CC-CEDICT 键为原形）：apples->apple, flies->fly, boxes->box
                lem = None
                if t.endswith('ies') and len(t) > 4 and t[:-3] + 'y' in EN2ZH_GLOSS:
                    lem = (t[:-3] + 'y', EN2ZH_GLOSS[t[:-3] + 'y'], 1)
                elif t.endswith('es') and t[:-2] in EN2ZH_GLOSS:
                    lem = (t[:-2], EN2ZH_GLOSS[t[:-2]], 1)
                elif t.endswith('s') and not t.endswith('ss') and t[:-1] in EN2ZH_GLOSS:
                    lem = (t[:-1], EN2ZH_GLOSS[t[:-1]], 1)
                elif t.endswith('ing') and (t[:-3] + 'e') in EN2ZH_GLOSS:
                    lem = (t[:-3] + 'e', EN2ZH_GLOSS[t[:-3] + 'e'], 1)
                elif t.endswith('ing') and t[:-3] in EN2ZH_GLOSS:
                    lem = (t[:-3], EN2ZH_GLOSS[t[:-3]], 1)
                matched = lem if lem else (t, t, 1)  # 未登录英文词原样保留
        segs.append(matched)
        i += matched[2]
    return segs

def _gloss_en2zh(text):
    segs = _seg_en(_tok_en(text))
    out = []
    for i, (key, zh, _sz) in enumerate(segs):
        if key == 'the' and zh == '':
            continue
        if key in ('a', 'an'):
            continue
        # 不定式 to（后接动词原形时）不译，避免"到完成/到得到"
        if key == 'to' and i + 1 < len(segs) and segs[i + 1][0] in _INF_VERBS:
            continue
        out.append(zh)
    return ''.join(out)

_INF_VERBS = {
    'complete', 'finish', 'help', 'see', 'know', 'say', 'go', 'come', 'do', 'make', 'get',
    'buy', 'learn', 'start', 'try', 'want', 'need', 'tell', 'find', 'give', 'take', 'write',
    'read', 'speak', 'meet', 'watch', 'eat', 'drink', 'sleep', 'run', 'walk', 'think', 'work',
    'play', 'study', 'wait', 'listen', 'open', 'close', 'use', 'understand', 'answer', 'ask',
    'call', 'send', 'show', 'teach', 'discuss', 'share', 'review', 'check', 'improve', 'arrive'}

_PROG_ZH = {'learn': '学', 'study': '学', 'work': '工作', 'read': '看', 'write': '写', 'watch': '看', 'play': '玩',
            'eat': '吃', 'sleep': '睡觉', 'wait': '等', 'listen': '听', 'run': '跑步', 'walk': '散步', 'cook': '做饭',
            'think': '想', 'rest': '休息', 'drive': '开车', 'clean': '打扫', 'shop': '购物', 'talk': '聊天',
            'drink': '喝', 'do': '做', 'practice': '练', 'swim': '游泳', 'live': '住', 'sit': '坐', 'stand': '站'}

def pipeline_en2zh(text):
    t = text.strip()
    if not t:
        return ''
    q = t.rstrip().endswith(('?', '!'))
    core = re.sub(r'[。.!！?？]+$', '', t).strip()
    toks = _tok_en(core)
    low = core.lower().replace("'", ' ').replace('  ', ' ').strip()
    if toks[:3] == ['what', 'is', 'wrong'] or low.rstrip('?') in ('what is wrong', 'whats wrong', 'what is wrong with you'):
        return '怎么了？' if 'with' not in low else '你怎么了？'
    if low.rstrip('.!?') in ('it is raining', 'it rains', 'is raining', 'raining'):
        return '外面下雨了。'
    if low.rstrip('.!?') in ('it is snowing', 'snowing'):
        return '外面下雪了。'
    m = re.match(r'^the weather is (not )?(?:very |really |so )?([a-z]+)(?: today| now| today\??)$', low.rstrip('?').strip())
    if m:
        spec = {'good': '很好', 'nice': '很好', 'great': '很好', 'fine': '不错', 'bad': '很糟', 'terrible': '很糟',
                'hot': '很热', 'cold': '很冷', 'warm': '很暖和', 'cool': '很凉快', 'sunny': '晴朗', 'cloudy': '多云', 'rainy': '下雨'}
        adj = m.group(2)
        if adj in spec:
            z = spec[adj]
            if m.group(1):
                z = '不太好' if adj in ('good', 'nice', 'great', 'fine') else ('不' + z[1:] if z.startswith('很') else '不' + z)
            return '今天天气' + z + '。'
    if toks[:2] == ['where', 'is'] or toks[:2] == ['where', 'are']:
        return _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '在哪里？'
    if toks[:3] == ['where', 'can', 'i'] and 'buy' in toks[:5]:
        bi = toks.index('buy')
        return '我在哪里可以买' + _gloss_en2zh(' '.join(x for x in toks[bi + 1:] if x not in ('the', 'a', 'an'))) + '？'
    if toks[:3] == ['how', 'much', 'is']:
        return _gloss_en2zh(' '.join(x for x in toks[3:] if x != 'the')) + '多少钱？'
    if toks[:2] == ['how', 'much']:
        return _gloss_en2zh(' '.join(x for x in toks[2:] if x not in ('the', 'is'))) + '多少钱？'
    if toks[:3] == ['what', 'time', 'is']:
        return '现在几点了？'
    if toks[:4] == ['how', 'is', 'the', 'weather'] or toks[:5] == ['how', 'is', 'the', 'weather', 'today']:
        return '今天天气怎么样？'
    if toks[:3] == ['how', 'is', 'it']:
        return '怎么样？'
    if toks[:2] == ['how', 'about']:
        return _gloss_en2zh(' '.join(toks[2:])) + '怎么样？'
    if toks[:3] == ['how', 'do', 'i'] and 'get' in toks[:5]:
        return '怎么去' + _gloss_en2zh(' '.join(x for x in toks[4:] if x not in ('the', 'get', 'to'))) + '？'
    if toks[:2] == ['how', 'to'] and 'get' in toks[:4]:
        gi = toks.index('get')
        rest = toks[gi + 2:] if gi + 1 < len(toks) and toks[gi + 1] == 'to' else toks[gi + 1:]
        return '怎么去' + _gloss_en2zh(' '.join(x for x in rest if x != 'the')) + '？'
    _tell5 = toks[:5]
    if _tell5 in (['could', 'you', 'please', 'tell', 'me'], ['can', 'you', 'please', 'tell', 'me']) \
            or toks[:4] in (['could', 'you', 'tell', 'me'], ['can', 'you', 'tell', 'me']):
        rest = ' '.join(toks[5:]) if len(_tell5) == 5 and len(toks) >= 5 and _tell5[2] == 'please' else ' '.join(toks[4:])
        r = pipeline_en2zh(rest)
        if r:
            return '请问' + r.rstrip('。？?!') + '？'
    if toks[:2] == ['it', 'is'] and toks[2:3] == ['raining']:
        return '外面下雨了。'
    if toks[:2] == ['it', 'is'] and toks[2:3] and toks[2] in ('snowing', 'windy'):
        return {'snowing': '外面下雪了', 'windy': '外面刮风了'}[toks[2]] + ('。' if not q else '？')
    if toks[:2] == ['i', 'am'] or toks[:2] == ['i', 'was']:
        rest = toks[2:]
        if rest and rest[0] == 'not':
            adj = _gloss_en2zh(' '.join(rest[1:]))
            return '我不' + adj + '。' if adj else None
        if len(rest) > 2 and rest[0] == 'a' and rest[1] in ('bit', 'little'):
            adj = _gloss_en2zh(' '.join(rest[2:]))
            if adj:
                return '我有点' + adj + '。'
        if rest and rest[0] in ('very', 'really', 'so'):
            adj = _gloss_en2zh(' '.join(rest[1:]))
            if adj:
                return '我很' + adj + '。'
        if rest and rest[0].endswith('ing'):
            base = rest[0][:-3]
            if base + 'e' in _PROG_ZH:
                base = base + 'e'
            if base in _PROG_ZH:
                tail = ''
                if rest and rest[-1] == 'now':
                    rest = rest[:-1]; tail = '现在'
                return tail + '我在' + _PROG_ZH[base] + _gloss_en2zh(' '.join(rest[1:])) + '。'
        adj = _gloss_en2zh(' '.join(rest))
        if adj:
            return '我很' + adj + '。'
        return None
    if toks[:2] in (['you', 'are'], ['are', 'you']):
        g = _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the'))
        if g:
            return ('你是不是' + g + '？') if toks[0] == 'are' else ('你很' + g + '。')
        return None
    if toks[:2] == ['i', 'like']:
        return '我喜欢' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '。'
    if toks[:2] == ['i', 'want']:
        if len(toks) > 2 and toks[2] == 'to':
            return '我想' + _gloss_en2zh(' '.join(x for x in toks[3:] if x not in ('the', 'to'))) + '。'
        return '我想要' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '。'
    if toks[:2] == ['i', 'need']:
        return '我需要' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '。'
    if toks[:2] == ['i', 'have']:
        return '我有' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '。'
    if toks[:2] == ['let', 'us']:
        return '我们' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '吧。'
    if toks[:2] == ['can', 'you']:
        return '你会' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '吗？'
    if toks[:2] == ['do', 'you']:
        return '你' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '吗？'
    if toks[:2] == ['this', 'is']:
        return '这是' + _gloss_en2zh(' '.join(x for x in toks[2:] if x != 'the')) + '。'
    if len(toks) >= 5 and toks[0] == 'the' and toks[2] == 'here' and toks[3] == 'is':
        x = _gloss_en2zh(' '.join([toks[1]]))
        rest = toks[4:]
        deg = ''
        if rest and rest[0] in ('very', 'really', 'so'):
            rest = rest[1:]; deg = '很'
        adj = _gloss_en2zh(' '.join(w for w in rest if w != 'the'))
        if x and adj:
            return '这里的' + x + deg + adj + '。'
    if len(toks) >= 5 and toks[0] in ('my', 'your', 'his', 'her') and 'is' in toks:
        k = toks.index('is')
        x = _gloss_en2zh(' '.join(toks[1:k]))
        rest = toks[k + 1:]
        neg = ''
        if rest and rest[0] in ('very', 'really', 'so'):
            rest = rest[1:]
        elif rest and rest[0] == 'not':
            rest = rest[1:]; neg = '不'
        adj = _gloss_en2zh(' '.join(w for w in rest if w not in ('the', 'a', 'an')))
        poss = {'my': '我的', 'your': '你的', 'his': '他的', 'her': '她的'}[toks[0]]
        if x and adj:
            return poss + x + neg + '很' + adj + '。'
    if toks[:3] == ['the', 'weather', 'is']:
        adj = _gloss_en2zh(' '.join(toks[3:]))
        return ('今天天气' + adj + '。') if adj else None
    if toks[:3] == ['the', 'food', 'is']:
        adj = _gloss_en2zh(' '.join(toks[3:]))
        return ('这个菜很' + adj + '。') if adj else None
    if toks[:2] == ['i', 'feel']:
        rest = [x for x in toks[2:] if x not in ('the', 'a', 'an')]
        timew = ''
        if rest and rest[-1] in ('today', 'now', 'tonight'):
            timew = {'today': '今天', 'now': '现在', 'tonight': '今晚'}.get(rest[-1], '')
            rest = rest[:-1]
        deg = ''
        if rest and rest[0] in ('very', 'really', 'so'):
            rest = rest[1:]; deg = '很'
        elif rest and rest[0] == 'not':
            adj = _gloss_en2zh(' '.join(rest[1:]))
            if adj:
                return '我' + timew + '不' + adj + '。'
        adj = _gloss_en2zh(' '.join(rest))
        if adj:
            return '我' + timew + '感觉' + deg + adj + '。'
        return None
    if toks[:2] == ['thank', 'you']:
        if len(toks) > 3 and toks[2] == 'for':
            rest = ' '.join(x for x in toks[3:] if x not in ('the',))
            g = _gloss_en2zh(rest)
            if g:
                return '谢谢你的' + g + '。'
        return '谢谢你。'
    # ---- v5.1 英译中长句/复杂句模式 ----
    lowc = low.rstrip('?')
    # because A, B -> 因为A，所以B
    m = re.match(r'^because (.+?), (.+)$', lowc) or re.match(r'^since (.+?), (.+)$', lowc)
    if m:
        a = _gloss_en2zh(m.group(1))
        b = _gloss_en2zh(m.group(2))
        if a and b:
            return '因为' + a + '，所以' + b + '。'
    # although A, B -> 虽然A，但是B
    m = re.match(r'^although (.+?), (.+)$', lowc) or re.match(r'^though (.+?), (.+)$', lowc)
    if m:
        a = _gloss_en2zh(m.group(1))
        b = _gloss_en2zh(m.group(2))
        if a and b:
            return '虽然' + a + '，但是' + b + '。'
    # if A, B -> 如果A，就B
    m = re.match(r'^if (.+?), (.+)$', lowc)
    if m:
        a = _gloss_en2zh(m.group(1))
        b = _gloss_en2zh(m.group(2))
        if a and b:
            return '如果' + a + '，就' + b + '。'
    # in order to A, B -> 为了A，B
    m = re.match(r'^in order to (.+?), (.+)$', lowc)
    if m:
        a = _gloss_en2zh(m.group(1))
        b = _gloss_en2zh(m.group(2))
        if a and b:
            return '为了' + a + '，' + b + '。'
    # S need X to Y -> S需要X来Y
    m = re.match(r'^(we|i|you|they|he|she) need (.+?) to (.+)$', lowc)
    if m:
        subj = {'we': '我们', 'i': '我', 'you': '你', 'they': '他们', 'he': '他', 'she': '她'}[m.group(1)]
        x = _gloss_en2zh(m.group(2))
        y = _gloss_en2zh(m.group(3))
        if x and y:
            return subj + '需要' + x + '来' + y + '。'
    # S need to VP -> S需要VP
    m = re.match(r'^(we|i|you|they|he|she) need (?:to )?(.+)$', lowc)
    if m:
        subj = {'we': '我们', 'i': '我', 'you': '你', 'they': '他们', 'he': '他', 'she': '她'}[m.group(1)]
        y = _gloss_en2zh(m.group(2))
        if y:
            return subj + '需要' + y + '。'
    # comparative: A is more/er ADJ than B -> A比B更ADJ
    _COMPAR_ZH = {'better': '好', 'worse': '差', 'bigger': '大', 'smaller': '小', 'faster': '快', 'slower': '慢',
                  'harder': '难', 'easier': '容易', 'cheaper': '便宜', 'longer': '长', 'shorter': '短',
                  'taller': '高', 'stronger': '强', 'more': '多', 'less': '少'}
    m = re.match(r'^(.+?) is (?:much |far |really |so )?(more |less )?([a-z]+) than (.+)$', lowc)
    if m and (m.group(3) in _COMPAR_ZH or m.group(3) in ('important', 'expensive', 'beautiful', 'interesting', 'complicated', 'difficult', 'popular', 'convenient')):
        a = _gloss_en2zh(m.group(1))
        b = _gloss_en2zh(m.group(4))
        if m.group(3) in _COMPAR_ZH:
            adj = _COMPAR_ZH[m.group(3)]
        else:
            adj = {'important': '重要', 'expensive': '贵', 'beautiful': '漂亮', 'interesting': '有趣',
                   'complicated': '复杂', 'difficult': '难', 'popular': '流行', 'convenient': '方便'}.get(m.group(3), '')
            if m.group(2) == 'less ':
                adj = '不' + adj
        if a and b and adj:
            return a + '比' + b + '更' + adj + '。'
    # I am ADJ because B -> 我有点ADJ因为B
    m = re.match(r"^i am (.+?) because (.+)$", lowc)
    if m:
        adj = _gloss_en2zh(' '.join(w for w in m.group(1).split() if w not in ('a', 'bit', 'little', 'very', 'really', 'so', 'not')))
        b = _gloss_en2zh(m.group(2))
        if adj and b:
            neg = '不' if any(w in ('not', "n't") for w in m.group(1).split()) else ''
            deg = '有点' if ('bit' in m.group(1) or 'little' in m.group(1)) else '很'
            return '我' + deg + neg + adj + '，因为' + b + '。'
    g = _gloss_en2zh(core)
    if g and re.search(r'[\u4e00-\u9fff]', g):
        return g.rstrip('。') + ('？' if q else '。')
    return None

# ================================================================
# n-gram 流畅度语言模型 + 乱码检测
# ================================================================
def _lm_words(s):
    return re.findall(r"[a-z']+", s.lower())

_LM_UNI, _LM_BI = Counter(), Counter()
for _v in TM.get('zh2en', {}).values():
    _ws = ['<s>'] + _lm_words(_v) + ['</s>']
    _LM_UNI.update(_ws)
    _LM_BI.update(zip(_ws, _ws[1:]))
EN_VOCAB = set(w for w in _LM_UNI if w not in ('<s>', '</s>'))
EN_VOCAB |= {w for w in ' '.join(EN2ZH_GLOSS.keys()).split()}
EN_VOCAB |= EN_FUNC | EN_ADJ

def _fluency_en(text):
    ws = ['<s>'] + _lm_words(text) + ['</s>']
    if len(ws) < 3:
        return -99.0
    score = 0.0
    Vn = max(len(_LM_UNI), 1)
    for a, b in zip(ws, ws[1:]):
        pu = (_LM_UNI.get(b, 0) + 0.5) / (sum(_LM_UNI.values()) + 0.5 * Vn)
        cb = _LM_BI.get((a, b), 0)
        ca = _LM_UNI.get(a, 0)
        pb = (cb + 0.5 * pu * 2) / (ca + 1.0)
        score += np.log2(max(pb, 1e-9))
    unk = sum(1 for w in ws[1:-1] if w not in EN_VOCAB)
    score -= 2.5 * unk
    return score / len(ws)

def _is_gibberish_en(text):
    if not text:
        return True
    ws = _lm_words(text)
    if not ws:
        return True
    junk = sum(1 for c in text if not (c.isalnum() or c.isspace() or c in ".,'!?-"))
    if junk / max(len(text), 1) > 0.10:
        return True
    unk = sum(1 for w in ws if w not in EN_VOCAB and not w.isdigit())
    if unk / len(ws) > 0.30:
        return True
    if len(ws) >= 4:
        bi = Counter(zip(ws, ws[1:]))
        if bi and bi.most_common(1)[0][1] >= 3:
            return True
    joined = ' '.join(ws)
    for p in range(2, 6):
        seg = ws[-p:]
        if len(ws) >= 2 * p and ' '.join(seg) in joined[:len(joined) - len(' '.join(seg))]:
            return True
    if re.search(r'(.)\1{3,}', text):
        return True
    return False

_ZH_VOCAB = set()
for _tab in (TM.get('zh2en', {}), TM.get('en2zh', {})):
    for _k in list(_tab.keys()) + list(_tab.values()):
        _ZH_VOCAB |= set(_k)
_ZH_VOCAB |= set(ZH2EN_GLOSS.keys())
_ZH_VOCAB |= set(EN2ZH_GLOSS.values())

def _is_sane_zh(text):
    if not text:
        return False
    chars = [c for c in text if '\u4e00' <= c <= '\u9fff']
    if len(chars) < max(1, int(0.5 * len(re.sub(r'[\s，。！？.,!?]', '', text)))):
        return False
    ok = sum(1 for c in chars if c in _ZH_VOCAB)
    return len(chars) == 0 or ok / len(chars) >= 0.5

# ================================================================
# 神经先验解码（beam search + KV cache + 防退化 + 词库偏置）
# ================================================================
_PE = {}
def pe(L):
    if L not in _PE:
        pos = np.arange(L, dtype=np.float32)[:, None]
        i = np.arange(0, D, 2, dtype=np.float32)[None, :]
        ang = pos / np.power(10000.0, i / D)
        p = np.zeros((L, D), dtype=np.float32)
        p[:, 0::2] = np.sin(ang); p[:, 1::2] = np.cos(ang)
        _PE[L] = p
    return _PE[L]

def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)

def layer_norm(x, g, b, eps=np.float32(1e-5)):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * g + b

def run_encoder(src):
    L = src.shape[1]
    h = (W['emb.weight'][src[0]] * SCALE + pe(L)).astype(np.float32)
    for i in range(N_ENC):
        p = f'enc.{i}'
        q = (h @ W[p + '.attn.q.weight'].T + W[p + '.attn.q.bias']).reshape(L, H, DH).transpose(1, 0, 2)
        k = (h @ W[p + '.attn.k.weight'].T + W[p + '.attn.k.bias']).reshape(L, H, DH).transpose(1, 0, 2)
        v = (h @ W[p + '.attn.v.weight'].T + W[p + '.attn.v.bias']).reshape(L, H, DH).transpose(1, 0, 2)
        att = softmax(q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(DH)), axis=-1)
        ctx = (att @ v).transpose(1, 0, 2).reshape(L, D)
        o = ctx @ W[p + '.attn.o.weight'].T + W[p + '.attn.o.bias']
        h = layer_norm(h + o, W[p + '.ln1.weight'], W[p + '.ln1.bias'])
        a = np.maximum(h @ W[p + '.ff.0.weight'].T + W[p + '.ff.0.bias'], 0)
        f2 = a @ W[p + '.ff.2.weight'].T + W[p + '.ff.2.bias']
        h = layer_norm(h + f2, W[p + '.ln3.weight'], W[p + '.ln3.bias'])
    return h[None]

def build_cross_kv(mem):
    kv = []
    for i in range(N_DEC):
        p = f'dec.{i}.cross'
        k = (mem[0] @ W[p + '.k.weight'].T + W[p + '.k.bias']).reshape(-1, H, DH).transpose(1, 0, 2)
        v = (mem[0] @ W[p + '.v.weight'].T + W[p + '.v.bias']).reshape(-1, H, DH).transpose(1, 0, 2)
        kv.append((k, v))
    return kv

def step_batch(x_ids, sk, sv, cross_kv, t):
    B = len(x_ids)
    h = (W['emb.weight'][x_ids] * SCALE + pe(t + 1)[-1]).astype(np.float32)
    for i in range(N_DEC):
        p = f'dec.{i}'
        z = h @ W[p + '.attn.qkv.weight'].T + W[p + '.attn.qkv.bias']
        q = z[:, :D].reshape(B, H, DH)
        k = z[:, D:2 * D].reshape(B, H, DH)
        v = z[:, 2 * D:].reshape(B, H, DH)
        if sk[i] is None:
            sk[i] = k[:, :, None, :]; sv[i] = v[:, :, None, :]
        else:
            sk[i] = np.concatenate([sk[i], k[:, :, None, :]], axis=2)
            sv[i] = np.concatenate([sv[i], v[:, :, None, :]], axis=2)
        K, V_ = sk[i], sv[i]
        att = np.einsum('bhd,bhtd->bht', q, K) / np.float32(np.sqrt(DH))
        att = softmax(att, axis=-1)
        ctx = np.einsum('bht,bhtd->bhd', att, V_).reshape(B, D)
        o = ctx @ W[p + '.attn.o.weight'].T + W[p + '.attn.o.bias']
        h = layer_norm(h + o, W[p + '.ln1.weight'], W[p + '.ln1.bias'])
        p2 = f'{p}.cross'
        mk, mv = cross_kv[i]
        q2 = (h @ W[p2 + '.q.weight'].T + W[p2 + '.q.bias']).reshape(B, H, DH)
        att2 = np.einsum('bhd,hld->bhl', q2, mk) / np.float32(np.sqrt(DH))
        att2 = softmax(att2, axis=-1)
        ctx2 = np.einsum('bhl,hld->bhd', att2, mv).reshape(B, D)
        o2 = ctx2 @ W[p2 + '.o.weight'].T + W[p2 + '.o.bias']
        h = layer_norm(h + o2, W[p + '.ln2.weight'], W[p + '.ln2.bias'])
        a = np.maximum(h @ W[p + '.ff.0.weight'].T + W[p + '.ff.0.bias'], 0)
        f = a @ W[p + '.ff.2.weight'].T + W[p + '.ff.2.bias']
        h = layer_norm(h + f, W[p + '.ln3.weight'], W[p + '.ln3.bias'])
    return h @ W['emb.weight'].T

def _is_bad_repeat(out, nxt):
    if len(out) >= 2 and out[-1] == nxt and out[-2] == nxt:
        return True
    if len(out) >= 1 and out[-1] == nxt:
        tok = VOCAB[nxt] if 0 <= nxt < len(VOCAB) else ''
        if '▁' in tok:
            return True
        if len(tok) == 1 and not ('\u4e00' <= tok <= '\u9fff'):
            return True
        if len(tok) == 1 and tok in _ZH_NO_REDUP:
            return True
    for p in range(1, 9):
        if len(out) >= 2 * p and out[-p:] == out[-2 * p:-p] and nxt == out[-p]:
            return True
    return False

def _logsumexp(x):
    m = x.max()
    return m + np.log(np.exp(x - m).sum())

def neural_translate(text, direction):
    hits = _dict_hits(text, direction)
    bias_terms = _term_bias_ids(hits, direction)
    src = np.array([encode(text, direction)], dtype=np.int64)
    cross_kv = build_cross_kv(run_encoder(src))
    start_tok = T2EN if direction == 'en2zh' else T2ZH
    sk = [None] * N_DEC
    sv = [None] * N_DEC
    logits = step_batch(np.array([start_tok]), sk, sv, cross_kv, 0)
    lg0 = logits[0].astype(np.float64).copy()
    lg0[[PAD, BOS, T2EN, T2ZH]] = -1e9
    lp = lg0 - _logsumexp(lg0)
    cand = np.argsort(-lp)[:BEAM]
    beams, finished = [], []
    for c in cand:
        if int(c) == EOS:
            finished.append((float(lp[c]), []))
        else:
            beams.append([float(lp[c]), [int(c)], 0])
    for t in range(1, MAX_LEN):
        if not beams:
            break
        rows = [b[2] for b in beams]
        if sk[0] is not None and sk[0].shape[0] != len(beams):
            for i in range(N_DEC):
                sk[i] = sk[i][rows]; sv[i] = sv[i][rows]
        step_in = np.array([b[1][-1] for b in beams])
        logits = step_batch(step_in, sk, sv, cross_kv, t)
        new_cands = []
        for bi, (score, toks, row) in enumerate(beams):
            lg = logits[bi].astype(np.float64).copy()
            lg[[PAD, BOS, EOS, UNK, T2EN, T2ZH]] = -1e9
            for term, tgt in bias_terms:
                kk = 0
                while kk < min(len(toks), len(tgt)) and toks[len(toks) - 1 - kk] == tgt[kk]:
                    kk += 1
                if kk == len(toks) and kk < len(tgt):
                    lg[tgt[kk]] += DICT_BIAS
            order = np.argsort(-lg)[:64]
            good = []
            for c in order:
                if lg[c] <= -1e8:
                    break
                if not _is_bad_repeat(toks, int(c)):
                    good.append(int(c))
                if len(good) >= BEAM:
                    break
            if not good:
                continue
            lg_masked = np.full(len(lg), -1e9)
            for c in good:
                lg_masked[c] = lg[c]
            lp2 = lg_masked - _logsumexp(lg_masked)
            for c in good:
                if c == EOS:
                    L = len(toks)
                    finished.append(((score + float(lp2[c])) / (max(L, 1) ** LEN_NORM_ALPHA), toks))
                else:
                    new_cands.append((score + float(lp2[c]), toks + [c], bi))
        if not new_cands:
            break
        new_cands.sort(key=lambda x: -x[0])
        kept = new_cands[:BEAM]
        for i in range(N_DEC):
            if sk[i] is not None:
                sk[i] = sk[i][[b[2] for b in kept]]
                sv[i] = sv[i][[b[2] for b in kept]]
        beams = [[sc, toks, k] for k, (sc, toks, _o) in enumerate(kept)]
        if not beams and finished:
            break
    for sc, toks, _r in beams:
        L = len(toks)
        finished.append((sc / (max(L, 1) ** LEN_NORM_ALPHA), toks))
    if not finished:
        return None, False
    finished.sort(key=lambda x: -x[0])
    for sc, toks in finished:
        out = decode(toks)
        ok = _is_gibberish_en(out) is False if direction == 'zh2en' else _is_sane_zh(out)
        if ok and out:
            return out, True
    return None, False

# ================================================================
# 总入口：TM 快路 -> 组合式管线 -> 神经先验（门控仲裁）
# ================================================================
def translate(text, direction=None, detail=False):
    t0 = time.time()
    text = text.strip()
    if not text:
        return ''
    direction = direction or detect(text)
    path = []
    out = None
    # 1) TM 快路
    tmv = tm_lookup(text, direction)
    if tmv:
        out, path = tmv, ['tm']
    # 2) 组合式管线
    if out is None:
        pipe = pipeline_zh2en(text) if direction == 'zh2en' else pipeline_en2zh(text)
        if pipe and re.search(r'[A-Za-z]', pipe) if direction == 'zh2en' else (pipe and re.search(r'[\u4e00-\u9fff]', pipe)):
            ok = not _is_gibberish_en(pipe) if direction == 'zh2en' else True
            if ok:
                out, path = pipe, ['pipeline']
    # 3) 神经先验（乱码门控；不过则回退组合式/词库兜底）
    if out is None:
        nt, ok = neural_translate(text, direction)
        if nt and ok:
            out, path = nt, ['neural']
        else:
            fb = pipeline_zh2en(text) if direction == 'zh2en' else pipeline_en2zh(text)
            if not fb:
                # 词库逐词兜底（未登录词原样保留，保证可读零乱码）
                if direction == 'zh2en':
                    fb = _fix_english(_gloss_zh2en(text), question=text.rstrip().endswith(('？', '?', '吗')))
                else:
                    fb = _gloss_en2zh(text)
                    if fb and not fb.rstrip().endswith(('？', '。', '！', '？')):
                        fb += '？' if text.rstrip().endswith('?') else '。'
            out, path = fb or text, ['fallback']
    # 终结标点归一（防神经路丢句末标点）
    if out:
        src_ends_q = text.rstrip().endswith(('？', '?', '吗'))
        src_ends_decl = text.rstrip().endswith(('。', '!'))
        if src_ends_q and out[-1] not in '?!？':
            out += '？' if direction == 'en2zh' else '?'
        elif src_ends_decl and out[-1] not in '.!?。！':
            out += '。' if direction == 'en2zh' else '.'
    ms = (time.time() - t0) * 1000
    if detail:
        print(f'[path={"+".join(path)} time={ms:.0f}ms]', file=sys.stderr)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--text', type=str, default=None)
    ap.add_argument('--dir', type=str, choices=['zh2en', 'en2zh'], default=None)
    ap.add_argument('--stdin', action='store_true')
    ap.add_argument('--detail', action='store_true')
    args = ap.parse_args()
    if args.stdin:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            print(translate(line, args.dir, args.detail))
    elif args.text is not None:
        print(translate(args.text, args.dir, args.detail))
    else:
        ap.print_help()

if __name__ == '__main__':
    main()

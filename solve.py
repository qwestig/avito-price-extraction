"""Обучение, локальная оценка и извлечение максимальной цены покупателя."""

import argparse
import csv
import math
import re
import tempfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

import baseline as base
from offer_rules import compare_offers, refine_spelling, revise_score
from service_rules import service_rate, service_score


def clean(text):
    return base.norm(base.HIDDEN.sub(' ', text))


token_re = re.compile(r'[а-яa-z]{2,}|[?!+%₽]|[\d]+(?:[.,]\d+)*|[всукяп]')


def terms(text):
    return ['N' if t[0].isdigit() else t[:5] for t in token_re.findall(text)]


def text_parts(c, span):
    msgs = c.messages
    k = span.index
    raw = msgs[k]['text']
    a = clean(raw[: span.start])
    b = clean(raw[span.end :])
    pre = next((clean(m['text']) for m in reversed(msgs[:k]) if m['side'] and clean(m['text'])), '')
    post = next((clean(m['text']) for m in msgs[k + 1 :] if m['side'] and clean(m['text'])), '')
    return a, b, pre, post


def text_features(c, span):
    """Слова до и после кандидата, ближайшие реплики продавца и символьные n-граммы."""
    a, b, prior, later = text_parts(c, span)
    l, r = terms(a)[-10:], terms(b)[:10]
    v = c.vertical
    bag = {'v' + v: 2.0, 'unit' + span.unit: 1.0, 'unit' + span.unit + v: 0.8}

    def add(key, wt):
        bag[key] = wt

    for name, tokens in [('L', l[::-1]), ('R', r), ('P', terms(prior)[-16:]), ('S', terms(later)[:16])]:
        primary = name in ('L', 'R')
        for k, t in enumerate(tokens):
            wt = 1.0 if primary else 0.65
            add(name + ' ' + t, wt)
            add(('b' if primary else 's') + t, wt * 0.75)
            add(v + name + t, wt * 0.6)
            if k + 1 < len(tokens):
                add(name + t + ' ' + tokens[k + 1], wt * 0.8)
            if primary and k <= 2:
                add(name + '@' + t, 1.0)
                if k == 0:
                    add(name + '=' + t, 1.8)
                    add(v + name + '=' + t, 0.85)
        if not tokens:
            add('empty' + name, 1.0)
    context = a[-20:] + '#' + b[:20]
    context = re.sub(r'\d+', '0', context)
    for k in (3, 4, 5):
        for i in range(len(context) - k + 1):
            t = context[i : i + k]
            add('c' + t, 0.52 if '#' not in t else 1.0)
    digit = re.sub(r'\D', '', span.raw)
    flags = [
        span.spelled,
        span.num >= 100,
        span.num >= 1000,
        re.search('[.,]', span.raw),
        span.unit,
        span.num % 10 == 0,
        span.num % 100 == 0,
        span.num > 0 and span.num < 10,
        span.num in range(1950, 2040),
        digit.startswith('0'),
        len(a + b) <= 3,
        '?' in b,
        not a,
        not b,
        bool(re.match(r'^\s*[-–—]\s*\d', b)),
        base.RANGE.search(a),
        base.MEASURE.search(b),
        base.LIMIT.search(a),
        base.DEAL.search(a),
        base.DEAL.search(b),
        base.ASK.search(prior),
        base.DISCOUNT.search(a),
        base.OTHER.search(a),
        base.OTHER.search(b),
        base.EXCLUDE.search(b),
    ]
    for j, value in enumerate(flags):
        if value:
            add('flag' + str(j), 1.25)
            add(v + 'flag' + str(j), 0.8)
    return bag


def text_matrix(chats, refs):
    hasher = FeatureHasher(n_features=2**18, alternate_sign=True)
    return normalize(hasher.transform(text_features(chats[i], z) for i, z in refs))


def text_fit(z, y, tr, te):
    clf = LogisticRegression(solver='liblinear', C=18, dual=True, max_iter=150, random_state=312)
    return clf.fit(z[tr], y[tr]).predict_proba(z[te])[:, 1]


def amount(span):
    if span.spelled:
        return None
    return base.comparable(span.raw) or span.num or None


def relative(v, w):
    """Приводим к близкому порядку величин. Например, 2.5 и 2450 могут обозначать миллионы и тысячи."""
    if not v or not w:
        return -1
    ratio = v / w
    return ratio * 1000 ** round(-math.log(ratio, 1000))


PATTERNS = [
    r'бюджет|предел|потолок|потян|расс?чит|располага|готов.*заплат|хотел.*улож|планиру|ориентир|хотя бы|финанс|только есть|имеется|есть на руках|денег|накоп|налич|у меня|у нас',
    r'заберу|за[бп]ра|отда[дшт]|отдаете|продад|сдад|сниму|куп[люи]|возьм|можно|даем|\bдам\b|предлаг|предлож|договор|давай|соглас|устро|беру|интерес|реально|расс?м',
    r'сколько|почем|какую|за что|входит|получается|правильно|точно|почему|объясните|то есть|понял|верно|уточн|получится|означа|у вас|в итоге|итого',
    r'другие|другой|наш[ле]|выстав|сказали|говорили|написали|говорят|стоит|стоят|вообще|написано|указан|объявлен|купил|взял|брал|стоил|предлагали|предложили|раньше|авито оцен|куплен',
    r'первонач|рассроч|обмен|бартер|доплат|по частям|платеж|взнос|оценив|налог|переплат|кредит|комисси|залог|предопл|аванс|оплатить сразу',
    r'заберете|покупаете|выкуп|сколько дадите|дадите за|хочу продать|отдам|готов отдать|сдать|продам|возьмете|на продаж|прода[ею]|примете|интересует покупка|ваша цена|сколько хотите',
    r'скидк|сниз|подвин|дорог|поторг|больш|скин|сброс|миним|уступ|торг|последн|край',
    r'нет|не готов|не прод|не интерес|мало|низк|дешев|меньше|дорого|не смо|не отдам|без торг|не серьез|не устро|не пойдет|лож|предложение|спасибо|удач|не рассматрива',
    r'давай|забирай|приезжа|соглас|когда|хорошо|ладно|да\b|можно|самовывоз|оформля|договорились|скоро|по рукам|напиш|готов',
    r'цен[уыа]|бюджет|сумм|сколько хоч|с[оа]ориентиру|предлагайте|хотите за|почем|денег|финанс|оцените|предложите|на какую|на что рассчитываете|желаете получить',
    r'какой год|пробег|какой объем|какой размер|марка|модель|комплект|диаметр|на скольк|количество|кв\b|квадрат|метр|площадь|человек|толщин|ширин|длин|месяц|сколько лет|какого числа|час|дата|сколько штук',
    r'выезжа|надума|приед|интересно|забер|не устро|подума|если что|пишите|звоните|набери|хорошего дня|благодар|жду|срочн|договор|отказ|сейчас|сегодня|завтра|смогу|могу',
    r'сдела|работ|заказ|услуг|уборк|бригада|мастер|собрать|ремонт|материал|сроки|установ|трансфер|достав|выезд|задача',
    r'оператив|состояни|айфон|техник|компьютер|приставк|авто|машин|выкуп|коробк|кузов|видеокарт|экран|бензин|шевроле|акб|ваз|лада|пробег|года|учет|двигатель',
    r'дорог|не готов|не устра|откаж|не интерес|жал[ьк]|извините|благодар|спасибо|понял|буду думать|не потяну|поищу|не смогу',
]
semantic = [re.compile(r) for r in PATTERNS]
UNITS = re.compile(
    r'^(?:т|к|р|[кk]к|тр|руб|рублей|тыс|тысяч|млн|мил|тыщ|мл|₽|труб|трублей|рубля|т₽|млнруб|млнрублей|слово)$'
)


def indicators(string):
    return [int(bool(r.search(string))) for r in semantic]


def location_signals(a, b, pre, post):
    pieces = [a[-18:], b[:22], pre[-180:], post[:180]]
    feats = [x for text in pieces for x in indicators(text)]
    feats += [
        bool(
            re.search(
                r'(?:бюджет на услугу до|бюджет|цена|сумма|есть|за все|по цене|планирую|торг до|готов отдать|я хочу|на руках|только|имеется|всего|хочу|готов за|максимум)\W*$',
                a,
            )
        ),
        bool(
            re.search(
                r'^(?:\W*)(?:наличными|это край|дам|дадите|давай|отда[шд]|интерес|сойдет|норм|договоримся|пойдет|и по рук|предлож|еще куда|согласен|устроит|готов|выкуп|край|максимум|потолок|и он ваш|не отдадите|реально|торг|возможно|надумаете|если что|можно|сейчас|смогу|заберу|могу|возьму)',
                b,
            )
        ),
        bool(
            re.search(
                r'^(?:\W*)(?:это |очень |слишком )?(?:много|дорог|не (?:потяну|готов\b|заберу|возьму|дам|могу|хочу)|все вместе|что входит|в наличии|за (?:доставку|все|оба)|правильно|верно|получается|указано|доставка|плюс|комиссия|только за|за что)',
                b,
            )
        ),
        bool(
            re.search(
                r'(?:\bдо|бюджет|уложить|в пределах|на сумму|в районе|не дороже|хотелось бы|собрать|готов купить)',
                a[-26:],
            )
        ),
        bool(
            re.search(
                r'(?:пробег|модель|на (?:завтра|сегодня)|ваз|вес|категория|размер|площадь|длина|ширина|высота|я живу|года)\W*$',
                a,
            )
        ),
        bool(re.match(r'^(?:\W*)(?:\b(?:и|в|за)\b\s*)?\d', b)),
        bool(
            re.match(
                r'^\W*(?:г\b|года|кв|штук|шт|штука|куб|сотк|сло|час|лет|см|мм|дн|руб/км|фото|км|соток|х\d|гб|gb|лет|л\b|чел|проц|пар|экз|месяц|этаж|взрос|мест|комнат|сантим|килограм|кг|гр|метр|килом)',
                b,
            )
        ),
        bool(
            re.match(
                r'^\W*(?:тыс|руб|[рт])?\s*(?:/мес|в месяц|в сутки|за кв|в день|за ночь|за сотку|за шт|с ку|плюс ку|коммуналк)',
                b,
            )
        ),
        bool(re.search(r'^\s*\W*(?:нет|дорог|мало|не[т ]|да\W|соглас|забирай|удачи)', post)),
        bool(
            re.search(
                r'сколько (?:вы )?(?:готовы|дадите|хотите|предложите)|какую сумму|бюджет|цен[ау] (?:у вас|ваша)|ваш[ау] цен|оцен[иу]|готовы (?:отдать|заплатить)|какой (?:ваш )?бюдж',
                pre,
            )
        ),
        bool(
            re.search(
                r'из них|входит|написано|указано|сказали|где|вообще|разве|покупал|предложили|брал за|раньше|стоил|в другом месте|уже нашел',
                a[-42:],
            )
        ),
        bool(
            re.search(
                r'на услугу от|торг на|скинуть|скидку|скидка|доплат|залог|достав[кч][а-я]* (?:в|стоит)|сверху|первый взнос|в качестве|комисси',
                a[-25:],
            )
        ),
        bool(re.search(r'\bза\W*$', a)),
        bool(re.search(r'\bпо\W*$', a)),
        bool(re.search(r'\d+\s*[-–—/]\s*$', a)),
        bool(re.match(r'[-–—/]\s*\d', b)),
        bool(re.search(r'\d', pre)),
        bool(re.search(r'\d', post)),
    ]
    return feats


def extra_matrix(chats, refs):
    """Сопоставляем цену с более ранними и поздними суммами каждой стороны."""
    by_chat = {}
    for i, z in refs:
        by_chat.setdefault(i, []).append(z)
    rows = []
    for i, spans in by_chat.items():
        c = chats[i]
        msgs = c.messages
        texts = [clean(m['text']) for m in msgs]
        seller_quotes = []
        for j, m in enumerate(msgs):
            if not m['side']:
                continue
            for match in base.DIGITS.finditer(texts[j]):
                v = base.comparable(match[0])
                if v and v < 1e10:
                    seller_quotes.append((j, v))
        amounts = [amount(z) for z in spans]
        parts = [text_parts(c, z) for z in spans]

        def cue(a, b):
            return sum(
                [
                    bool(base.DEAL.search(a[-32:])),
                    bool(base.DEAL.search(b[:30])),
                    bool(base.LIMIT.search(a[-30:])),
                    bool(base.WANT.search(a)),
                    bool(base.OFFER_END.search(b)),
                    bool(re.search(r'\bза\W*$', a)),
                ]
            )

        strength = [cue(a, b) for a, b, *_ in parts]
        for j, (z, v, (a, b, pre, post)) in enumerate(zip(spans, amounts, parts)):
            features = location_signals(a, b, pre, post)
            money = bool(UNITS.match(z.unit))
            features.extend(
                [
                    money,
                    strength[j],
                    max(strength) - strength[j],
                    sum(strength) > strength[j],
                    sum(strength),
                    bool(v and v >= 10 and v % 5 == 0),
                    z.num == 0,
                    bool(re.search(r'[a-zа-я]$', msgs[z.index]['text'][: z.start].lower())),
                    bool(re.match(r'^[а-яa-z]', msgs[z.index]['text'][z.end :].lower())),
                ]
            )
            for side in (-1, 1):
                qs = [(k, w) for k, w in seller_quotes if (k - z.index) * side > 0]
                ratios = [relative(v, w) for k, w in qs]
                close = min(ratios, key=lambda r: abs(r - 1), default=-1)
                nearest = min(qs, key=lambda t: abs(t[0] - z.index), default=(-1, 0))
                features.extend(
                    [
                        len(qs),
                        close,
                        min(abs(close - 1), 2),
                        close == 1,
                        0.45 < close < 1,
                        1 < close <= 1.6,
                        relative(v, nearest[1]),
                        min(abs(nearest[0] - z.index), 20) if qs else -1,
                    ]
                )
                other = [k for k in range(len(spans)) if (k - j) * side > 0]
                ratios = [relative(v, amounts[k]) for k in other]
                near = min(ratios, key=lambda r: abs(r - 1), default=-1)
                features.extend(
                    [
                        near,
                        max((strength[k] for k in other), default=-1),
                        sum(0.5 <= r < 1 for r in ratios),
                        sum(1 < r <= 2 for r in ratios),
                        sum(r == 1 for r in ratios),
                        any(0.60 < r < 1 and strength[k] for k, r in zip(other, ratios)),
                        any(1 < r < 1.6 and strength[k] for k, r in zip(other, ratios)),
                        sum(k for k in strength if k > strength[j]),
                        sum(spans[k].index == z.index for k in other),
                        sum(spans[k].unit != '' for k in other),
                    ]
                )
            rows.append(features)
    return np.asarray(rows, dtype=np.float32)


MEASURE = re.compile(
    r'^(?:\s*(?:кг|км|мм|см|гб|gb|[км]вт|человек[ау]?|лет|дней|соток|градус\w*|час\w*|м²|м2|квадратов|пачек|года?|стульев|литр\w*|коробок|вечера|утра|пачки|средств[ао]|проема|месяц\w*|недел\w*|размер\w*|фото|процентов|шт|штук\w*)\b|%|[:х*x×]\s*\d)'
)
EXPLICIT = re.compile(
    r'(?:бюджет\w*|не (?:более|дороже|больше)|(?:хотел|хотелось) бы|максимум|потолок|на руках|предложить|рассчитыва\w*|готовы? (?:заплатить|платить|купить|отдать|забрать)|(?:могу|готов) дать|предлагаю|могу выложить|забрал бы|готов оплатить|примете|отдашь|продадите|дам|готова заплатить|маг[уо] дать|сниму|куплю|давайте|есть только|возьму|заберу)(?: на услугу)?(?: до| за| около| на| в| по)?\W*$'
)
ACCEPT = re.compile(
    r'^\W*(?:гото[вф]|договорим|устроит|не отдадите|не продадите|согласны|заберу|возьму|продадите|отдадите|дадите|выкупите|реально|предлагаю|хватит|отдам|сниму|обсуждаемо|заказ|по рукам|сойдет|край|максимум|потолок|сможем|даю|могу|дам|если надумаете|если решите|не рассматриваете|возможно|надумаете|в наличии есть|согласитесь)'
)
REJECT = re.compile(
    r'^\W*(?:(?:это|мне|слишком|уже|прям|тогда|очень|для меня|мы)\s+){0,3}(?:дорог|много\b|не (?:готов[аы]?\b|куплю|возьму|могу|дам|устраива|потяну|буду|хочу|заберу|согласен))'
)
DISCOUNT = re.compile(
    r'\b(?:скидочк\w*|скидк\w*|сброс\w*|доплат\w*|сверху|скин\w*|минус|прибав\w*|взнос|скинуть|залог|предоплат\w*)(?: на| в| еще| хотя бы| примерно| буквально| с меня| готов| готова){0,3}\W*$'
)
ELSEWHERE = re.compile(
    r'\b(?:в другом месте|в магазине|у других|на озон\w*|предложили|я уже|у конкурентов|я в итоге|были|покупал\w*|новый на|брал|продавал\w*|купил\w*|новая|он ее|изначально|отдал|выставил\w*|жесть|я бы за \w+ купил новый|новый|нашел|нашли|продал[аи]?|обходилось|обошлось|я заказал[аи]?)(?:\s+\w+){0,2} за$'
)
OTHER = re.compile(
    r'^(?:\s*[-,])?\s*(?:доставка\b|нашел|нашли|стоит новый|скидк|сверху|доплат|по цене доставки|не (?:моя|ваша) цена|это цена (?:за|с)|в наличии\?|(?:новый|новую) (?:возьму|куплю)|уже (?:купил|взял)|я (?:сам|лучше) |в (?:магазине|объявлении))'
)
HOUR = re.compile(r'(?:после|к|в|завтра в|время|встретимся в|ближе к|сегодня в)$')
DATE = re.compile(r'^\d{1,2}[:.]\d\d$')


def contextual(c, span, raw, lr):
    """Уточняем оценку по ближайшим словам, типу суммы и ответу продавца."""
    a, b, pre, _ = text_parts(c, span)
    l = base.RANGE.sub('', a).strip()[-62:]
    r = b[:55]
    score = base.adjust(c, span, raw)
    unit = bool(span.unit)
    explicit = EXPLICIT.search(l) or ACCEPT.search(r)
    small = span.num <= 100 and not unit
    if re.search(
        r'\b(?:пробег|проехал|рост|вес|сколько квадрат\w*|доплат\w*)(?: примерно| не выше| максимум| около| до)?\W*$',
        l,
    ):
        return 0.1 * raw
    if (
        re.search(
            r'(?:была|вчера еще стоило|сказали|говорили|раньше было) (?:точно )?(?:не больше )?$', l + ' '
        )
        and not explicit
    ):
        return 0.15 * raw
    if re.search(r'спасибо за$|(?:я )?лучше за$', l) and not re.search(r'готов|заберу|куплю', r):
        return raw * 0.25
    if re.search(r'не продали.{0,12}за$', l) or re.search(r'(?:уступите|отдадите|сдадите|продадите) за$', l):
        return max(0.68, raw)
    if (
        re.search(r'бюджет|какую сумму|сколько .{0,14}готов|сколько хотите|цену предл', pre)
        and re.search(r'за$|в районе$|максимум$|бюджет$', l)
        and raw > 0.09
    ):
        return max(0.56, score)
    if (
        not unit
        and re.search(r'обмен|бартер', a)
        and re.search(
            r'(?:ваз|модель|хундай|шевроле|фокус|приор[ау]|мерседес|бмв|тойот[уа]|камри|киа|айфон|iphone|лада|хонду|мазд[уа])\W*$',
            a,
        )
    ):
        return raw * 0.06
    if (
        re.search(r'доставк[аиу] (?:по \w+ )?(?:стоит|выйдет|не более|около|примерно|будет)?\W*$', l)
        and 'бюджет' not in l
    ):
        return raw * 0.12
    if small and (
        MEASURE.search(b)
        or re.search(r'\d\s*[*xх×:]\s*$', a)
        or re.search(
            r'(?:размер|рост|цвет|модель|ваз|фокус|вес|высота|площадь|диаметр|нас будет|пачек)\W*$', l
        )
    ):
        return 0.05 * raw
    if (
        not unit
        and HOUR.search(l)
        and (DATE.match(span.raw) or span.num < 25)
        and re.search(
            r'завтра|приед|на месте|утра|вечера|позвон|врем|подъе|удобно|просмотр|смотреть|свободно|перенес|дата',
            a + ' ' + b + ' ' + pre,
        )
    ):
        return 0.08 * raw
    if (
        not unit
        and not b
        and span.num
        and re.search(
            r'(?:градус|размер|рост|сколько (?:человек|лет|квадрат\w*|комнат)|какой пробег|пробег какой|сколько (?:у вас )?памяти|сколько (?:гб|метров))',
            pre,
        )
        and not explicit
    ):
        return raw * 0.12
    if (
        REJECT.search(r)
        and not re.search(r'больше$|дороже$', l)
        or DISCOUNT.search(l)
        or ELSEWHERE.search(l)
        or OTHER.search(r)
    ):
        return 0.10 * raw
    if re.search(r'не (?:расс?матриваете|отдадите|договоримся)', r) and (
        unit or span.num > 5 or l.endswith('за')
    ):
        return max(0.72, raw)
    if re.search(r'ошиб[сл]|опечат[ак]|неправильно написал|поправка|имел.?(?: в)? виду', l) and (
        unit or span.num > 5
    ):
        return 0.999
    if re.search(
        r'^(?:\W*)(?:не больше|это потолок|это край|дам\b|могу отдать|я наберу|наскребу|соберу|если надумаете|бюджет\b|как вам\b|готов купить|и заберу|не можете\?)',
        r,
    ) and (unit or span.num >= 5):
        return max(0.68, score)
    if re.search(
        r'варианты на$|(?:я |мы )?готов[ыа]? оплатить$|пределах$|мо[гж]\w* дать$|магу дать$|забрал бы(?: сразу)? за$',
        l,
    ) and (unit or span.num > 10):
        return max(0.64, score)
    if re.search(r'(?:у меня|у нас|в наличии)$', l) and re.match(r'^есть\b', r):
        return max(0.65, score)
    if (
        unit
        and not (span.spelled and raw < 0.10)
        and re.search(r'\b(?:на руках|бюджет|до|потолок|не более|рассчитываю|максимум)$', l)
        and not re.search(r'достав|комис|процент|по времени|платеж|площад|залог|по размер|ипотек', l)
    ):
        return max(0.68, score)
    if (
        not unit
        and base.RANGE.fullmatch(a)
        and not b
        and span.num >= 5
        and re.search(r'предлаг|предлож|какую цену|бюджет|готовы|сумму|рассчитыва|по цене', pre)
    ):
        return max(0.68, score)
    if score > raw:
        strong = explicit or re.search(
            r'(?:примете|куплю|готов|выкупите) за$|(?:предл[оа]|потолок|бюдж|на руках|кредит|могу дать|готов|хотел|в район|расс?чит|финанс|деньги|возмож|ближе к|цену вижу|вижу цену|сумма|дума[лт]|не более|потян|предлож|соглас|накоп|располага)',
            l,
        )
        if not (strong or unit and span.spelled or base.DEAL.search(l + ' ' + r) and l.endswith('за')):
            score = 0.6 * raw + 0.4 * score
        elif raw < 0.065 and not explicit:
            score = 0.7 * raw + 0.3 * score
    if (
        score < raw
        and not base.EXCLUDE.search(b)
        and not base.DISCOUNT.search(a)
        and not base.MEASURE.search(b)
    ):
        score = 0.6 * score + 0.4 * raw
    if (
        re.search(r'хотел[аои]?сь? бы|(?:не|нр) (?:более|дороже|больше)|хотели бы|максимум|бюджет', l)
        and re.match(r'^(\W*|(?:\W*за (?:день|час|работу|услугу|все))\W*)$', b)
        and (unit or span.num >= 100)
    ):
        score = max(score, 0.65)
    if re.match(
        r'^\W*(?:бюджет|дам\b|могу дать|устроит|могу предложить|если решите|даю\b|заберу|для меня потолок|куплю\b|не интересует\?|возьму)',
        b,
    ):
        score = max(score, 0.66)
    if re.search(r'не могу|максимум|потолок|это все|больше нет|только', b[:23]) and re.search(
        r'наличные|у меня|на руках|бюджет', l
    ):
        score = max(score, 0.67)
    if c.vertical == 'Services':
        if not (a or b) and lr < 0.12 and not base.ASK.search(pre):
            score *= 0.62
        if not a and not b and re.search(r'квадрат|градус|сколько (?:мест|лет|метров|штук)', pre):
            return 0.12 * raw
        if (
            re.search(r'(?:если (?:да|верно)|запишите|записаться)', b)
            and span.num >= 500
            and not a
            and re.search('верно|правильно|можно', b)
        ):
            return max(score, 0.52)
        if (
            unit
            and not (span.spelled and raw < 0.10)
            and re.search(r'интересно|подойдет|устроит|готовы|договоримся', b)
            and span.unit in ('р', 'руб', '₽', 'рублей')
            and not re.search(r'оплата|приобрел|предложили|сказали|чек|стоит|продам', a)
        ):
            score = max(score, 0.55)
            explicit = True
        if (
            not unit
            and (
                re.search(r'градус|какая температура|ширина|размеры', pre)
                and not re.search(r'цену|сколько хотите|бюджет|сумм', pre)
            )
            and not re.search(r'за$|бюджет', l)
        ):
            return raw * 0.12
        if re.search(r'в(?:роде)?\s*максимум', b) and not unit and 'градус' in pre:
            return raw * 0.1
        if (
            not explicit
            and not re.search(r'предел|бюдж|цену вижу|хотелось|ближе к|не более|планирую|расс?чит|думал', l)
            and (lr < 0.13 or raw < 0.07)
            and not re.search(r'за (?:все|всё)|договор|сдела|можно|купите|отда|выкуп|поедет|пойдет', r)
        ):
            score = min(score, raw + 0.04)
        if (
            re.search(r'градус|температур|длин[ау]|размер|какая площадь|сколько квадрат|высот|ширин', pre)
            and not unit
            and not explicit
        ):
            score *= 0.32
        if (
            re.search(
                r'предложил|предлагают|у (?:других|меня)|уже делал|в прошлый раз|платил|отдал|заплатила|езжу на|я в прошлом|в прошлом году',
                l,
            )
            and not explicit
            and not re.search(r'бюдж|налич|потолок|максимум', l)
        ):
            score *= 0.7
    return score


def precise(c, z):
    """Восстанавливаем написание составных цен из оригинального текста."""
    text = c.messages[z.index]['text']
    b = text[z.end :]
    if c.vertical == 'Realty':
        suffix = re.match(r'(?:/мес|\+\s*(?:к[уУ]|коммуналка|счетчики))\b', b, re.I)
        if suffix:
            return z.raw + suffix.group()
    if not z.unit and not z.spelled:
        suffix = re.match(r"(?:\s*(?:[.·’']\s*)\d{3}|\s+000)(?!\d)(?:\s*" + base.UNIT + r")?", b, re.I)
        if suffix and (re.search('[.,]', z.raw) or re.fullmatch(r'\d{1,3}', z.raw)):
            return z.raw + suffix.group()
        suffix = re.match(r'(?:\s*тисч(?:\s+рублей)?|мили+он|тысч|тыщи)\b', b, re.I)
        if suffix:
            return z.raw + suffix.group()
    return z.raw


def select_prices(chats, refs, ratings, limits, *, refine_services=True, refine_offers=True):
    """Отсекаем слабые варианты и учитываем повторные ставки и единицы измерения."""
    by_chat = [{} for _ in chats]
    for (i, z), p in zip(refs, ratings):
        chat = chats[i]
        if refine_offers or (refine_services and chat.vertical == 'Services'):
            context = text_parts(chat, z)
            if refine_services and chat.vertical == 'Services':
                p = service_score(chat, z, p, context)
            if refine_offers:
                p = revise_score(chat, z, p, context)
        if p > 0.08 and (z.raw not in by_chat[i] or p > by_chat[i][z.raw][0]):
            by_chat[i][z.raw] = p, z
    thresholds = dict(zip(base.VERTICALS, limits))
    pred = []
    for c, lookup in zip(chats, by_chat):
        threshold = thresholds[c.vertical]
        if not lookup or max(x[0] for x in lookup.values()) < threshold:
            pred.append(base.NONE)
            continue
        ranked = base.order({t: a[0] for t, a in lookup.items()}, c.vertical)
        price = ranked[0][0]
        if max(x[0] for x in lookup.values()) >= 0.999:
            for t, (value, z) in lookup.items():
                if value >= 0.999 and re.search('ошиб|поправка|опечат|имел', text_parts(c, z)[0]):
                    price = t
        if c.vertical == 'Services':
            # Сравниваем суммы за одну услугу, если покупатель повысил ставку.
            v = base.comparable(price)
            if v:
                for other, score in ranked[1:]:
                    w = base.comparable(other)
                    left = text_parts(c, lookup[other][1])[0]
                    if (
                        w
                        and v < w <= v * 1.35
                        and score > 0.5
                        and re.search(r'давайте|готов|предлагаю', left)
                    ):
                        price = other
        elif not any(a[0] >= 0.999 for a in lookup.values()):
            v = base.comparable(price)
            if v:
                for other, score in ranked[1:]:
                    w = base.comparable(other)
                    if (
                        w
                        and score >= 0.54
                        and relative(w, v) == 1
                        and len(other) > len(price)
                        and score >= ranked[0][1] - 0.18
                    ):
                        price = other
        chosen = lookup[price][1]
        if refine_offers:
            chosen = compare_offers(c, chosen, lookup)
        result = precise(c, chosen)
        if refine_services and c.vertical == 'Services' and result == chosen.raw:
            result = service_rate(c, chosen, text_parts(c, chosen))
        if refine_offers:
            result = refine_spelling(c, chosen, result)
        pred.append(result)
    return pred


SEEDS = (23, 71)
LIMITS = (0.37, 0.40, 0.38, 0.335)


def build_groups(chats):
    """Объединяем строки с общими chat_id или идентичными диалогами."""
    from sklearn.model_selection import GroupKFold

    groups = {}

    def parent(key):
        if groups.setdefault(key, key) != key:
            groups[key] = parent(groups[key])
        return groups[key]

    for chat in chats:
        groups[parent(chat.chat_id)] = parent(str(chat.messages))
    ids = [parent(c.chat_id) for c in chats]
    fold = np.empty(len(chats), dtype=int)
    for k, (_, idx) in enumerate(GroupKFold(n_splits=5).split(chats, groups=ids)):
        fold[idx] = k
    return fold


class PriceExtractor:
    """Общие данные для обучения нескольких моделей с разными разбиениями."""

    def __init__(self, chats):
        self.chats = chats
        self.refs, self.basic, self.y = base.dataset(chats)
        self.index = np.asarray([i for i, _ in self.refs])
        self.features = np.hstack((self.basic, extra_matrix(chats, self.refs)))
        # Хеширование не требует построения словаря по тестовым примерам.
        self.sparse = text_matrix(chats, self.refs)

    def predict(self, train, test, baseline=False, *, compare=False):
        """В режиме сравнения используем одни и те же оценки моделей для V2, V3 и V4."""
        if np.any(train & test):
            raise ValueError('Пересечение обучающих и проверочных диалогов')
        tr, te = train[self.index], test[self.index]
        test_indices = np.flatnonzero(test)
        rows = [self.chats[i] for i in test_indices]
        local_index = np.cumsum(test) - 1
        refs = [(local_index[i], z) for i, z in self.refs if test[i]]
        if baseline:
            prob = base.predict(
                (None, self.basic[tr], self.y[tr]), (refs, self.basic[te], None), [23, 71, 139, 257, 521]
            )
            return base.choose(base.rank(rows, refs, prob), rows)
        cat = base.predict((None, self.features[tr], self.y[tr]), (refs, self.features[te], None), SEEDS)
        linear = text_fit(self.sparse, self.y, tr, te)
        model_score = 0.6 * cat + 0.4 * linear
        # Сохраняем часть исходной оценки даже при срабатывании правил.
        revised = np.array(
            [
                contextual(rows[i], z, score, lr_score)
                for (i, z), score, lr_score in zip(refs, model_score, linear)
            ]
        )
        ratings = 0.75 * revised + 0.25 * model_score
        current = select_prices(rows, refs, ratings, LIMITS)
        if compare:
            v2 = select_prices(rows, refs, ratings, LIMITS, refine_services=False, refine_offers=False)
            v3 = select_prices(rows, refs, ratings, LIMITS, refine_offers=False)
            return v2, v3, current
        return current


def compare_folds(model, train, folds):
    # Для V3 пятую часть тоже разбирали, поэтому она служит диагностикой.
    original = np.full(len(train), base.NONE, dtype=object)
    v2 = original.copy()
    v3 = original.copy()
    updated = original.copy()
    for k in range(5):
        print(f'Часть {k+1} из 5', flush=True)
        fit = (folds >= 0) & (folds != 4) & (folds != k)
        test = folds == k
        idx = np.flatnonzero(test)
        original[idx] = model.predict(fit, test, baseline=True)
        v2[idx], v3[idx], updated[idx] = model.predict(fit, test, compare=True)
    for label, mask in [('Четыре части вместе', folds != 4), ('Отложенная часть', folds == 4)]:
        idx = np.flatnonzero(mask[: len(train)])
        rows = [train[i] for i in idx]
        for version, prices in [('v1', original), ('v2', v2), ('v3', v3), ('v4', updated)]:
            print(label, version)
            base.evaluate(rows, prices[idx])


def write_csv(path, chats, prices):
    """Проверяем ответы до записи и после чтения временного CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = [c.chat_id for c in chats]
    if len(set(ids)) != len(ids) or len(prices) != len(ids):
        raise ValueError('Проверьте число диалогов и ответов')
    for chat, price in zip(chats, prices):
        exact = any(not m['side'] and price in m['text'] for m in chat.messages)
        if not price or price != price.strip() or (price != base.NONE and not exact):
            raise ValueError(f'Некорректный фрагмент для {chat.chat_id}')
    with tempfile.NamedTemporaryFile(
        'w', encoding='utf-8', newline='', dir=path.parent, delete=False
    ) as file:
        csv_file = Path(file.name)
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['chat_id', 'target_price'])
        writer.writerows(zip(ids, prices))
    try:
        with csv_file.open(encoding='utf-8', newline='') as file:
            reader = csv.reader(file, strict=True)
            if next(reader) != ['chat_id', 'target_price'] or list(reader) != [
                list(row) for row in zip(ids, prices)
            ]:
                raise ValueError('Ошибка проверки записанного CSV')
        csv_file.replace(path)
    finally:
        csv_file.unlink(missing_ok=True)
    print(path, len(prices), 'строк, цен', sum(y != base.NONE for y in prices))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=Path('data'),
        help='Каталог с train.csv, val.csv и test.csv (по умолчанию data/)',
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Сравнить V1–V4 на val и групповых разбиениях train',
    )
    args = parser.parse_args()
    for part in ('train', 'val', 'test'):
        path = args.data_dir / f'{part}.csv'
        if not path.is_file():
            parser.error(f'Отсутствует {path}. Укажите папку с исходными CSV через --data-dir.')

    train, val, test = (base.load(args.data_dir, part) for part in ('train', 'val', 'test'))
    print(f'Диалогов: train={len(train)}, val={len(val)}, test={len(test)}', flush=True)
    model = PriceExtractor(train + val + test)
    part = np.repeat([0, 1, 2], [len(train), len(val), len(test)])
    # Для каждого диалога отдельно проверяем, выделилось ли точное написание цели.
    val_candidates = np.unique(model.index[model.y & (part[model.index] == 1)])
    total = sum(chat.target != base.NONE for chat in val)
    print(f'Цена среди кандидатов на val: {len(val_candidates)} из {total}', flush=True)

    if args.compare:
        print('Базовая модель на val.csv', flush=True)
        base.evaluate(val, model.predict(part == 0, part == 1, baseline=True))
        v2, v3, current = model.predict(part == 0, part == 1, compare=True)
        print('V2 на val.csv', flush=True)
        base.evaluate(val, v2)
        print('V3 на val.csv', flush=True)
        base.evaluate(val, v3)
    else:
        current = model.predict(part == 0, part == 1)
    print('V4 на val.csv', flush=True)
    base.evaluate(val, current)

    print('Обучение на train + val и предсказание для test', flush=True)
    prices = model.predict(part < 2, part == 2)
    write_csv(Path('answer.csv'), test, prices)

    if args.compare:
        folds = np.full(len(part), -1)
        folds[part == 0] = build_groups(train)
        compare_folds(model, train, folds)


if __name__ == '__main__':
    main()

"""Базовая модель, выделение кандидатов, правила и метрика точного совпадения."""

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier

VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
NONE = 'NONE'


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list
    target: str | None


def load(data_dir, part):
    with (data_dir / f'{part}.csv').open(encoding='utf-8', newline='') as f:
        return [
            Chat(r['chat_id'], r['vertical'], json.loads(r['payload']), r.get('target'))
            for r in csv.DictReader(f)
        ]


# Удалять метки из строки нельзя, так как сместятся позиции исходной цены.
HIDDEN = re.compile(r'<[^>]+>|\\u[0-9a-fA-F]{4}')
THOUSAND = r'(?:тыс(?:яч[аиуе]?|ч)?|тыщ[аиу]?|ты[чр]|т[ыи]с[яи]ч|тсч|тч|т|[кk])'
MILLION = r'(?:миллион(?:а|ов)?|милион(?:а|ов)?|лям(?:а|ов|он)?|лимон(?:а|ов)?|млн|мил[ьл]?|мл|кк|м)'
RUB = r'(?:руб(?:л(?:ей|я|ь|е))?|рэ|р|[₽$€])'
# Точку сохраняем внутри сокращения т.р. и в конце т.р., но обычно она
# не входит в разметку после одиночных "тыс", "руб" и "млн".
UNIT = rf'(?:т\s*[./]\s*р\.?|(?:млн|мил)\.\s*руб\.?|лур|тиш|ть|ка\b|(?:{MILLION}|{THOUSAND})(?:\.?\s*{RUB})?|{RUB})(?![а-яa-z])'
NUMBER = r'(?:\d{1,4}(?:[ \u00a0\u202f]+\d{3}(?!\d)){1,2}|\d+ +00(?=\s*руб)|\d+(?:[.,’\x27]\d+){0,2})'
WORDS = (
    r'(?:один|одну|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|'
    r'одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|'
    r'семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|'
    r'шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|'
    r'пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|полтор[аы]|'
    r'тысяч[ауи]?|тыщ[ауи]?|миллион(?:а|ов)?|полмиллиона|лям(?:а|ов|он)?|'
    r'сотку|сотен|полтинник|десятку|пят[её]рку|косарь|рублей)'
)
DIGITS = re.compile(
    rf'(?:{NUMBER}\s*{MILLION}\s*\d{{2,3}}(?!\d)(?:\s*{UNIT})?'
    rf'|(?:\b(?:миллион|лям|тысяч|тыс|мил)\s+)?{NUMBER}(?:[ \xa0\u202f]*{UNIT})?)',
    re.I,
)
SPELLED = re.compile(rf'\b{WORDS}(?:\s+{WORDS}){{0,5}}\b', re.I)
WORD_AMOUNT = re.compile(r'тыс|тыщ|миллион|лям|сотку|сотен|полтинник|десятку|пят[её]рку|косарь|рублей', re.I)
OFFER = re.compile(
    r'за\b|предлож|предлаг|куп|заб[еи]|возьм|отда|продад|сдад|догово|бюдж|готов|максим|дам\b|даю\b|рассм|ден[ье]|потолок|налич|уступ|устро|на руках|располаг|сумм|дорог|торг|цен|запла|рассчит|край|хотел|пойд[её]т|соглас|отдам|продам|выкуп|брать|взя[лт]'
)


@dataclass
class Span:
    index: int
    start: int
    end: int
    raw: str
    num: float
    unit: str
    spelled: bool


def spans(i, text, masked):
    covered = set()
    for m in DIGITS.finditer(masked):
        s = m.group()
        digits = re.sub(r'\D', '', s)
        if len(digits) > 10:
            continue
        num = float(digits)
        if re.fullmatch(r'\d+[.,]\d{1,2}\D*', s):
            num = float(re.match(r'[\d.,]+', s.rstrip('.')).group().rstrip('.').replace(',', '.'))
        unit = re.sub(r'[\d.,\s]+', '', s)
        covered.update(range(m.start(), m.end()))
        yield Span(i, m.start(), m.end(), text[m.start() : m.end()], num, unit, False)
    for m in SPELLED.finditer(masked):
        if m.start() in covered or m.end() - 1 in covered:
            continue
        amount = WORD_AMOUNT.search(m.group())
        if (
            not amount
            and ' ' not in m.group()
            and not OFFER.search(masked[max(m.start() - 45, 0) : m.end() + 45])
        ):
            continue
        multi = ' ' in m.group() or amount
        yield Span(i, m.start(), m.end(), text[m.start() : m.end()], 0, 'слово' if multi else '', True)


def norm(s):
    return ' '.join(s.lower().replace('ё', 'е').split())


def flags(s, patterns):
    return [int(bool(p.search(s))) for p in patterns]


def patterns(*args):
    return [re.compile(s) for s in args]


LEFT = patterns(
    r'за\s*$',
    r'\bдо\s*$',
    r'\bпо\s*$',
    r'\bна\s*$',
    r'\bв\s*$',
    r'\bот\s*$',
    r'\bс\s*$',
    r'\b[вкс]\s*$',
    r'[a-zа-я]$',
    r'\d\s*[-–—/]\s*$',
    r'\d\S*\s*(?:до|или)\s*$',
    r'\d+\s*(?:[-–—]|до)\s*$',
    r'[+:-]\s*$',
    r'\d\S?\s*[xх*:/]\s*$',
    r'(?:за|готов|цена|сумм[ау]|нал|давай|бюджет|дам|даю|есть|возьму|даете|выкуп|предлагаю|хочу|отдам|предложить|максимум|край|только)\W*$',
    r'предл[оа]|готов|запла[чт]|заб[ие]|купл|хочу|сним[уа]|возьм|забрат|купит|рассм[оа]|приобр|выкуп',
    r'\bторг|уступ|скин|сброс|скид|дорог|сниз|подвин|дешев',
    r'бюдж|макс|могу|предел|потолок|распол[ао]г|рассчит|на руках|имеется|есть|сумм|в налич|ден[еь]|край|в район|отдал бы|устро|потян|хотел',
    r'\bцен|стоим|стоит|стоящ|выйдет|выходит|всего|получается|правильно|указа|объявлен|у вас',
    r'обмен|доплат|перв[а-я]* взнос|скидк|с доставк|комис|залог|платеж|рассроч',
    r'комнат|площад|час|размер|человек|пробег|метр|мощност|длин|высот|ширин|возраст|количест|год[ау]?\b|номер|модел',
    r'сколько|подскаж|како[йя]|почем|уточн',
    r'\d',
    r'бюдж',
    r'\bдам\b|даю|давай|отдам|отдал|миним|договор',
    r'\bто[рл]|не больше|хотя бы|\bвсего|дороже|более',
    r'\b(?:за|до)\W*\d+\s*[-–—]\s*$',
)
RIGHT = patterns(
    r'^\s*\?',
    r'^\s*[!?)]',
    r'^\s*[-–—/]\s*\d',
    r'^\s*(до|или)\s+\d',
    r'^\s*[+:]',
    r'^[а-яa-z]',
    r'^\s*[xх*:/]\s*\d',
    r'^\s*\d',
    r'^\s*[%№°]',
    r'^\W*(?:г\b|года?|лет|мес|день|дня|дней|час|мин|сут|взрос|чел|ч\b|дет|год|недел|янв|фев|март|апр|мая|июн|июл|авг|сент|окт|нояб|дек|числ|раз[а]?\b)',
    r'^\W*(?:метр|[кмс]м|кв|м2|м²|м\b|кг|гр|л\b|шт|штук|фото|куб|сот|этаж|комн|гб|гиг|gb|пробег|вольт|[agvwr]\b|тонн|пар[ыа]|мест|руб за|размер|спаль|машин|комплект|слайд)',
    r'заб[еи]|куп[ил]|приобр|возьм|взя[лт]|забр|беру|бер[её]м|выкуп|сним[ау]|прие|приед',
    r'отда|уступ|прода|отпуст|отд[оа]|одад|сдад|сда[тм]|прод[оа]|отда[её]|отпусти',
    r'рассмотр|рассматр|расмотр|расматр|вариант|реально|можно|возмож|интерес|устро|пойдет|соглас|готов|норм|договор|по рукам|надума|получитс|никак|отпиш|подума|напиш|пиши|звон|предл',
    r'сегодня|сейчас|завтра|прямо|сразу|быстр|самовывоз|оформ|через авито|с достав|вечером|сроч|прям щас',
    r'^\W*(?:за\b|это\b|стоит|цена|правильн|верно|указа|получается|выйдет|выходит|я так понял)',
    r'\bнал|на рук|ден[ье]|\bипот|\bбез торг|потолок|максим|к[ау]\b|бюдж|есть|предл|дам\b|даю\b|даете|давай',
    r'скидк|доплат|торг|обмен|скин|сброс|залог|пробег',
    r'\d',
    r'дорог|много|не (?:готов|потян|устро|рассм)|дороже',
    r'\bв месяц|\bза месяц|\bв сутки|коммунал|счетчик|\bку\b|\bк/у|\bдлительн',
)
AROUND = patterns(
    r'цен|стоим|сколько|поч[её]м|стоит|бюдж|деньг|руб|тыс|продам',
    r'бюдж|потоло|предел|макс|сумм|располаг|налич|на руках|рассчит|ипотек|денег|край|возможност|имею|уложи|планир',
    r'торг|скид|дешев|уступ|сброс|скин|выкуп|подума|сниз|дорог|предлож|предлага',
    r'заб[ие]|забр|отда|прода|куп|взя[лт]|возьм|прие[хд]|приобр|рассмотр|беру|запла|выкуп|готов|рассматр|сниму|аренд|сдад',
    r'сегодня|завтра|сразу|надума|налич|без осм|прямо|прие|соглас|сейчас|договор|давай|по рукам|устро',
    r'обмен|доплат|бартер|рассроч|взнос|платеж|кредит|комисси|первонач|коммун',
    r'достав|авито|отправ|оформ|заказ',
    r'\bнет\b|не могу|мал[оа]\b|неинтерес|не инте|откаж|отказ|не готов|не прод|не отд|не актуал|не рассматр|не пойд|не устро|не получ|не буд|не вар|не смог|не смо|не сдам|дешево|больше|смешно|не отдам|без торга|низк|меньше|удач|не хоч',
    r'сколько|почем|какая|какую|предлож|предлаг|сумм|рассчи|\bза что|за ск|бюдж|денег|хотит|ваша|готовы|вариант|устроит',
    r'\d|руб|тыс|млн|₽',
    r'\?',
    r'\bда\b|\bок\b|давай|можно|хорошо|договор|забирай|соглас|ладно|приезжа|устроит|готов|оформ|звонит|уступ|подъезж',
    r'\bкогда|\bкуда|\bгде|како[гй]|возраст|\bлет\b|час|год|пробег|\bкм|этаж|фото|метр|площадь|размер|объем|количеств|человек|стоимост|дата|числ|\bшт',
    r'бюдж',
    r'ремонт|работ|подробности|консультаци|нужно|требу|заявк|задача|услуг|сделать',
    r'\bза\s*\d',
    r'\bотда|\bпродам|хочу|\bдам\b|\bготов|оцен|выкуп|предлож|продать',
)


# Отдельные признаки для интерпретации суммы. В верхней границе диапазона
# берем левый контекст целиком, в том числе слова до нижней границы.
RANGE = re.compile(r'(?:от\s+)?\d+(?:[.,]\d+)?\s*(?:тыс|т|к|млн|₽|р)?\s*(?:[-–—]|до)\s*$')
PURCHASE = re.compile(
    r'куп(?:л|и|ят)|покупк|приобр|заб[еи]|забр|бер[уе]|вз[яе]|возьм|оформ|сн[ия]|аренд|выкуп|запла|потрат|закаж|оплат|платит|покупат'
)
DEAL = re.compile(
    r'отда[шдетлм]|отд[оа]ете|отпуст|прода[жтедшим]|расс?м[оа]тр|готов|договор|по рукам|устро|надума|забер|соглас|предл[оа]|сдат|сдад|забрат|куп[ил]|возьм|сним[уа]|интерес|беру|сделае|уступ|заплат|реально|пойдет|давай|сойдет|возможн|можно|получится|прие[хд]'
)
LIMIT = re.compile(
    r'бюдж|предел|потолок|макс|расс?чит|распол[ао]г|улож|позволить|в район|могу дать|готов\w* (?:дать|платить)|потян|по карман|планир|тяну|финанс|только и есть|не более|не больше|не выше|не дороже|хотел[аои]* бы|ориентир|примерно за|ближе к|есть только|исхожу из'
)
FUNDS = re.compile(
    r'\bнал(?:ич\w*|ик\w*)?\b|\bден[еь]|в налич|на рук|сумм|имеется|распол[оа]г|есть у меня|у (?:меня|нас)|всего есть|рубл[яей]'
)
WANT = re.compile(
    r'(?:предл[оа]\w*|запла\w*|дам|даю|могу дать|давайте|давай|хочу|отдам|продам|возьму|заберу|беру|куплю|сниму|по цене|за налич\w*|есть|соглас\w*|готов\w*|возьмете|устроит|налич\w*|договоримся|(?:у меня|у нас)(?: есть)?)(?:\s+(?:вам|только|сразу|за|до|на|по|в|еще|сегодня|всего|хотя бы|за него|за нее|дать|отдать|забрать|сейчас|вы))?\W*$'
)
DISCOUNT = re.compile(
    r'(?:скин\w*|скидк\w*|уступ\w*|подвин\w*|сбро\w*|сниз\w*|торг\w*|доплат\w*|добав\w*|прибав\w*|сверху|предоплат\w*|залог\w*|аванс\w*|взнос\w*|комисс\w*|доставк\w*)(?: на| в| по| еще| хотя бы| примерно| хотябы| будет| со стороны| максимум)?\W*$'
)
EXCLUDE = re.compile(
    r'^\W*(?:дорог|много|перебор|не (?:готов|буду|могу|хочу|возьму|куплю|заберу|рассматрив|потян|интерес|устраива|дам)|доплат|скидк|сверху|скин|залог|первый взнос|сброс|уступите на|на доставк|процент|руб скидк)'
)
OTHER = re.compile(
    r'купил|взял[аи]? за|продал|продавал|покупал|предлагали|предложили|отдавали|нашел|нашла|нашли|обошл|в объявлен|указано|написан|брали|брал за|сказали|говорил|у других|в магазин|соседнем|недавно|раньше|видел|есть по|стоят|получается|правильно|понимаю|указана|указали|подскажите это|это за|входит|другие|на сайте|озвучил|у вас цена'
)
ASK = re.compile(
    r'сколько(?:\s+\w+){0,3} (?:готов|хоч|плат|дад|предл|бюдж|расс?чит|може|видите)|за сколько|како[йяуюе]+ (?:у вас |ваш[аиу]? )?(?:цен|сум|бюдж)|\bпочем|бюджет|какую сум|предл[оа]|расс?чит|ваш[ауе] (?:цен|предл)|цен[ау] (?:видите|хотите)|стоимости (?:вы|рассм)|\bхотите\b|\bпредлагайте|ваши варианты'
)
MEASURE = re.compile(
    r'^\W*(?:км|мм|см|кг|час|минут|суток|соток|сотки|лет|год|метр|квадр|кв\b|\d?м[²2]|человек|штук|шт\b|пач|фото|проц|детей|ребен|эта[ж]|комнат|машин|дн[яе]|недел|месяц|пробег|размер|числа|гб|года|квартир|парков|павильон|килом|ук\b|uk\b|класс|литр|[гл]\b|гост|мест|сот\b|лош[а]|тонн|палет|сезон|янв|фев|март|апр|мая|июн|июл|авг|сент|окт|нояб|дек)'
)
MONEY_UNIT = re.compile(r'руб|₽|тыс|тыщ|мл|мил|лям|тр|^р$|^к$|слово|лур|кк|^т$|^м$|^ка$')
OFFER_END = re.compile(
    r'^\W*(?:по рукам|сегодня|дам\b|даю|нал|давай|готов|устр|предлож|интересно|заб[ие]|забр|беру|возьм|продад|сдад|договор|отда|расс?м|реально|возмож|никак|можно|и заб|куп|да\?|прие|сейча|пишит|соглас|пойдет|если надума|ни вам|сдела|выкуп|примете)'
)
UNRELATED = re.compile(
    r'(?:пробег|рост|вес|возраст|длина|высота|ширина|фото|размер|площадь|мотор|количество|двигатель|время|дата|сколько за|срок|расстояние|мощность|ваз|пежо|айфон|модель|объем|года|через)\W*$'
)


def cues(a, b, before, after, span, vertical):
    x = RANGE.sub('', a).strip()
    l, r = x[-52:], b[:42]
    za = bool(re.search(r'за\W*$', l))
    upto = bool(re.search(r'\bдо\W*$', l))
    units = bool(MONEY_UNIT.search(span.unit))
    measure = bool(MEASURE.search(r) or UNRELATED.search(l))
    cash = bool(FUNDS.search(l) or FUNDS.search(r))
    deal = bool(DEAL.search(l) or DEAL.search(r))
    cap = bool(LIMIT.search(l) or LIMIT.search(r))
    offer = bool(WANT.search(l) or OFFER_END.search(r))
    buyer = bool(PURCHASE.search(l) or PURCHASE.search(r))
    reject = bool(DISCOUNT.search(l) or EXCLUDE.search(r))
    alt = bool(OTHER.search(l) or OTHER.search(r))
    asked = bool(ASK.search(before))
    plausible = units or span.num >= 100 or (span.num > 0 and not measure)
    past = bool(re.search(r'не готов\w*|дорог\w*|не (?:заберу|куплю|возьму|дам)', l))
    signals = [
        za,
        upto,
        x != a,
        measure,
        units,
        cash,
        deal,
        cap,
        offer,
        buyer,
        reject,
        alt,
        asked,
        plausible,
        past,
        bool(EXCLUDE.search(r)),
        bool(DISCOUNT.search(l)),
        bool(WANT.search(l)),
        bool(OFFER_END.search(r)),
        bool(UNRELATED.search(l)),
        bool(FUNDS.search(l[-20:])),
        bool(FUNDS.search(r[:20])),
        bool(LIMIT.search(l[-24:])),
        bool(LIMIT.search(r[:22])),
        bool(DEAL.search(l)),
        bool(DEAL.search(r)),
        bool(ASK.search(after)),
        bool(OTHER.search(l)),
        bool(OTHER.search(r)),
        bool(re.match(r'\W*(?:за (?:штуку|кв|чел|метр|шт|месяц|сутки)|в месяц|в сутки|за все|за оба)', r)),
        bool(re.match(r'\W*(?:пробег|дата|какой год|какая площадь|размер|сколько лет)', before)),
        bool(re.search(r'(?:на сколько|насколько|сколько) (?:ски|уступ|сбро|сниж)', before)),
        bool(re.search(r'(?:за|до|в|на)\s*$', l)) and (buyer or deal or cap),
        bool(re.search(r'\b(?:по|за|до|в|на|хотя бы|хотябы|если|хочу|около|примерно|минимум)\s*$', l)),
        bool(
            re.match(
                r'^\W*(?:и |если |не )?(?:будет|есть|может|можете|можно|готов|да|нет|актуаль|ок|хорошо|норм|пожалуйста|устроит)',
                r,
            )
        ),
        bool(
            re.search(
                r'\b(?:продать|продам|сдать|отдам|отдать|заберете|возьмете|примете|выкуп|хочу за)',
                l + ' ' + r,
            )
        ),
    ]
    strong = (
        (za and deal)
        or (upto and (cap or units))
        or cap
        or offer
        or (cash and buyer)
        or (asked and len(l + r) < 22)
    )
    signals += [
        strong,
        sum((za, upto, units, cash, deal, cap, offer, buyer, asked)),
        strong and plausible and not (reject or alt or measure or past),
        units and (cap or cash or buyer),
        units and asked,
        units and deal,
        units and za,
        not span.unit and span.spelled,
        span.spelled and bool(span.unit) and strong,
        vertical == 'Services'
        and bool(
            re.search(r'выкуп|продать|отдать|отдам|продам|заберете|возьмете|примете|хочу за', l + ' ' + r)
        ),
    ]
    return signals


def extract(chat):
    """Формируем признаки каждого кандидата без использования целевой колонки."""
    msgs = chat.messages
    texts = [HIDDEN.sub(lambda m: '~' * len(m[0]), msg['text']).lower().replace('ё', 'е') for msg in msgs]
    dialog = [norm(re.sub(r'~+', ' ', s)) for s in texts]
    buyers = [i for i, m in enumerate(msgs) if not m['side']]
    candidates = [s for i in buyers for s in spans(i, msgs[i]['text'], texts[i])]
    candidates.sort(key=lambda s: (s.index, s.start))
    if not candidates:
        return
    prev, nxt = {}, {}
    j = -1
    for i, msg in enumerate(msgs):
        if msg['side']:
            j = i
        prev[i] = j
    j = -1
    for i in reversed(range(len(msgs))):
        if msgs[i]['side']:
            j = i
        nxt[i] = j
    seller = ' '.join(dialog[i] for i, m in enumerate(msgs) if m['side'])
    buyer = ' '.join(dialog[i] for i in buyers)
    common = [int(chat.vertical == v) for v in VERTICALS] + [
        len(msgs),
        len(buyers),
        len(seller),
        len(buyer),
        len(candidates),
        len(set(c.raw for c in candidates)),
        sum(bool(c.unit) for c in candidates),
        sum(not c.spelled for c in candidates),
        sum(c.num >= 100 for c in candidates),
    ]
    common += flags(seller, AROUND) + flags(buyer, AROUND)
    counts = Counter(c.index for c in candidates)
    values = [c.num for c in candidates]
    for k, s in enumerate(candidates):
        i, n, u = s.index, s.num, s.unit
        left = re.sub(r'~+', ' ', texts[i][: s.start])
        right = re.sub(r'~+', ' ', texts[i][s.end :])
        a, b = norm(left), norm(right)
        before = dialog[prev[i]] if prev[i] >= 0 else ''
        after = dialog[nxt[i]] if nxt[i] >= 0 else ''
        digits = re.sub(r'\D', '', s.raw)
        mention = re.compile(r'(?<!\d)' + re.escape(digits) + r'(?!\d)') if digits else None
        feats = [
            s.spelled,
            bool(u),
            u.endswith(('р', 'руб', 'рублей', '₽', 'рубля')),
            'м' in u,
            u in ('к', 'т', 'k', 'тр', 'тыс', 'тысяч'),
            '₽' in u,
            len(digits),
            len(s.raw),
            ',' in s.raw,
            '.' in s.raw,
            bool(re.search(r'\s', s.raw)),
            digits.startswith('0'),
            n,
            n % 5 == 0,
            n % 10 == 0,
            n % 50 == 0,
            n % 100 == 0,
            n % 500 == 0,
            n % 1000 == 0,
            1950 <= n <= 2035,
            n % 1 != 0,
            values.count(n),
            n == max(values),
            n == min(values),
            sum(v > n for v in values),
            k,
            len(values) - k - 1,
            i,
            len(msgs) - i - 1,
            i == buyers[0],
            i == buyers[-1],
            counts[i],
            prev[i] >= 0,
            nxt[i] >= 0,
            len(before),
            len(after),
            len(dialog[i]),
            len(a),
            len(b),
            len(a.split()),
            len(b.split()),
            '?' in b,
            '?' in a,
            bool(mention and mention.search(before)),
            bool(mention and mention.search(after)),
            bool(mention and mention.search(seller)),
            s.raw.lower() in before,
            s.raw.lower() in after,
            bool(re.fullmatch(r'\W*', a + b)),
            bool(re.fullmatch(r'\W*', b)),
            bool(
                re.fullmatch(
                    r'\W*(здравствуйте|привет|добры[йе] (день|вечер|утро)|доброе утро|приветствую)?\W*(за)?\W*',
                    a,
                )
            ),
            bool(OFFER.search(a[-35:])),
            bool(OFFER.search(b[:35])),
        ]
        feats += cues(a, b, before, after, s, chat.vertical)
        feats += flags(left[-45:], LEFT) + flags(right[:45], RIGHT)
        feats += flags(dialog[i], AROUND) + flags(before, AROUND) + flags(after, AROUND)
        feats += flags(a[-14:], LEFT[15:]) + flags(b[:18], RIGHT[11:])
        yield s, common + feats


def dataset(chats):
    provenance, features, labels = [], [], []
    for j, chat in enumerate(chats):
        for s, feats in extract(chat):
            provenance.append((j, s))
            features.append(feats)
            labels.append(s.raw == chat.target)
    return provenance, np.asarray(features, dtype=np.float32), np.asarray(labels)


def predict(train, sample, seeds):
    _, x, y = train
    refs, z, _ = sample
    scores = np.zeros(len(refs))
    for seed in seeds:
        model = CatBoostClassifier(
            iterations=500,
            depth=6,
            learning_rate=0.080,
            l2_leaf_reg=3.0,
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=6,
        )
        model.fit(x, y)
        scores += model.predict_proba(z)[:, 1] / len(seeds)
    return scores


def adjust(chat, span, score):
    """Учитываем локальные отказы, явные бюджеты, предложения и верх диапазона."""
    msg = chat.messages[span.index]['text']
    a = norm(HIDDEN.sub(' ', msg[: span.start]))
    b = norm(HIDDEN.sub(' ', msg[span.end :]))
    left = RANGE.sub('', a).strip()[-54:]
    right = b[:42]
    money = bool(MONEY_UNIT.search(span.unit)) and span.unit != 'м'
    small = span.num < 100 and not money
    date = (
        bool(re.search(r'(?:до конца|до начала|в конце|середин[еы])\W*$', left)) and 1900 <= span.num <= 2050
    )
    if re.search(
        r'(?:пробег|\bпосле|время|\bвзнос|залог|\bвозраст|\bскидку в|\bдоплат\w*|\bвыставил\w* за|\bпродаю за|\bпродан[ао]? за|\bбрали за|\bна перепродажу за)\W*$',
        left,
    ):
        return score * 0.14
    if re.search(
        r'\b(?:цену называют|оценили в|предлагали за|мне дали|общая сумма|объявлени[ия] (?:стоит |указана )?цен[ау]|вы написали)\W*$',
        left,
    ):
        return score * 0.22
    if (
        re.match(
            r'^\W*(?:вечера|утра|ночи|пачек|в наличии|литров|процентов|квартир[ыау]|шт\b|коробок|в цене уступить)',
            right,
        )
        and small
    ):
        return score * 0.14
    if re.search(r'(?:бюджет не позволяет|слишком дорого|нашел другой|покупал его|мне предлагали) за$', left):
        return score * 0.14
    if re.match(r'^\W*(?:авито )?оценка', right) or re.search(
        r'(?:авито оценка|авито оценивает|оценка авито)(?: (?:в районе|на|в))?\W*$', left
    ):
        return score * 0.24
    if re.match(r'^\W*(?:не интересует|интересует)\W*$', right) and re.search(r'обмен|бартер', left):
        return score * 0.15
    if re.match(r'^:\d\d\b', right) or (
        small
        and re.match(
            r'^(?:час|дн[яе]|недел|см\b|см[²2]|кв\b|квм|пач|кг|сот[ок]|фото|км|шт|месяц|лет\b|чел|метр)',
            right,
        )
    ):
        return score * 0.10
    if re.search(r'(?:дорого|дороговато|переплата) за$', left) or re.match(
        r'^\W*(?:это |тогда |очень )*(?:дорого|много\b|стоит [а-я])', right
    ):
        return score * 0.15
    if re.search(r'\bбольше$', left) and re.match(r'^\W*не (?:готов|могу|дам|потяну)', right):
        return max(0.68, score)
    # "Не рассматриваете?" адресовано продавцу. "Не рассматриваю" говорит покупатель.
    if re.match(
        r'^\W*не (?:расс?матриваете|расс?мотрит[еь]|договоримся|отдадите|продадите|сдадите|готовы отдать|интересно\s*\?)',
        right,
    ):
        return max(0.68, score)
    if re.search(
        r'\b(?:готов|готовы|согласны|согласен|договоримся|остан[оа]вимся) на$', left
    ) and not MEASURE.search(right):
        score = max(0.56, score)
    if re.search(
        r'\b(?:подумайте|могу купить|бюджет до|варианты на|все что есть|взял бы за|я бы взял за|потяну|готов предложить|наскреб вот)$',
        left,
    ) and not MEASURE.search(right):
        return max(score, 0.74)
    if re.search(
        r'\b(?:надумал|хотел|передумал|ошибся|ошиблась|имел в виду|имела в виду)\W*$', left
    ) and re.search(r'ошиб|имел.?(?: в)? виду', left):
        return max(score, 0.94)
    if re.match(
        r'^\W*(?:как вам|обсуждаемо|не (?:тебе|вам) не (?:мне|нам)|это край края|это потолок|если вдруг надумаете|последняя цена.{0,15}предложить|сможем (?:договор|расс?м)|интересует\s*\??$|могу (?:купить|приехать|сегодня|забрать)|предлагаю|могу в любо)',
        right,
    ):
        score = max(score, 0.62)
    if re.search(r'\b(?:за|по)$', left) and re.match(
        r'^(?:можно|куплю|хотя бы|договоримся|сможете (?:отдать|отправить))', right
    ):
        score = max(score, 0.68)
    if re.search(r'\bпредложить за \d+.{0,20}$', left) and money:
        score = max(score, 0.80)
    if re.match(r'^\d{2,}\b', right) and re.search(r'\bза$', left):
        return score * 0.25
    if (
        date
        or (MEASURE.search(right) and small and not DEAL.search(right))
        or re.match(r'^\W*(?:%|агентск|комисси|км\b|пробег)', right)
    ):
        return score * 0.14
    if EXCLUDE.search(right) or re.search(
        r'(?:наш[её]л|продавал|купил|(?<!бы )взял|брали|покупал|предложили|отдавали|продал[аи]?|уехал[ао]?)(?:\s+\w+)? за$',
        left,
    ):
        return score * 0.18
    if (DISCOUNT.search(left) and not re.search(r"за$", left)) or re.match(
        r'^(?:наш[её]л|говорят|не (?:дам|отдам|заберу|готов)|не интерес|не потяну|много\b|это дорого|мне дорого|в (?:цене|качестве) уступить)',
        right,
    ):
        return score * 0.28
    if re.match(r'^\W*(?:[-–—]|до)\s*\d', b) or re.search(r'\bот$', left):
        return score * 0.60
    if span.num <= 10 and right.startswith('. ') and not span.unit and not span.spelled:
        return score
    if a and not b and RANGE.fullmatch(a) and not span.spelled and chat.vertical in ('Transport', 'Realty'):
        score = max(score, 0.49)
    if re.search(
        r'(?:думал[аи]?|считал[аи]?|рассчитывал[аи]?) (?:в (?:район[еа]|ра[йи]не)|около|примерно|где-то)\W*$',
        left,
    ) and re.match(r'^будет\b', right):
        score = max(score, 0.51)
    if re.search(r'уступите за$', left) and money:
        score = max(score, 0.60)
    if span.spelled and not money and not (re.search(r'за$', left) and DEAL.search(right)):
        return score
    if (
        re.search(
            r'\b(?:бюджет\w*|максимум|пределах|расс?читыва\w*|располага\w*|позволить себе|на руках|есть только|возможность купить|ближе к|цена будет в районе|цену вижу|вижу цену|потолок|потяну|планирую|до|за наличные|у нас наличные|сумма|у меня есть|финансы ровно)(?: на услугу)?(?: до| на| в| всего| около)?\W*$',
            left,
        )
        and money
        and not re.fullmatch(r'до', left)
    ):
        score = max(score, 0.62)
    if re.search(r'\bза$', left) and not OTHER.search(left + ' ' + right):
        if (
            DEAL.search(left + ' ' + right)
            or PURCHASE.search(left + ' ' + right)
            or re.search(r'предлож|сделать|аренд|сда[чт]|хотел|выкуп|квартир|бюджет|на месяц', left)
        ) and not re.match(r'\W*за\b', right):
            score = max(score, 0.58)
        elif (
            not small
            and score > 0.12
            and not re.search(
                r'сколько|входит|озвучил|авито стоит|стоят|будет стоить|стоимость|\bцена|за что',
                left + ' ' + right,
            )
        ):
            score = max(score, 0.39)
    if re.match(
        r'^\W*(?:и по рукам|дам\b|даю\b|готов[ыа]? (?:купить|приехать|продать|сдать|отдать|забрать)|устроит вас|договоримся|отдадите|продадите|продашь|заберу|возьму|на руках|есть на руках|если надумаете|предлагаю|могу предложить|могу дать|максимум|бюджет\b|потолок)',
        right,
    ):
        score = max(score, 0.60)
    if re.search(
        r'(?:предложить|куплю|предлагаю|могу дать|заберу|готов отдать|рассмотрели бы продажу|арендовал бы|позволить себе|на руках|по цене планирую|наличными|деньги наличкой|финансы ровно)(?: за| в| по цене)?\W*$',
        left,
    ):
        score = max(score, 0.60)
    if a != RANGE.sub('', a) and (money or re.search(r'(?:за|до|бюджет|предлагаю)$', left)) and score > 0.10:
        score = max(score, 0.50)
    if re.search(r'(?:^|\b)(?:у нас|у меня|в наличии)\W*$', left) and re.match(r'^есть\b', right):
        score = max(score, 0.72)
    if re.search(r'\b(?:за|до|по)$', left) and (
        re.search(
            r'\b(?:отдадите|продадите|купить|продать|возьмете|сдадите|сниму|заберу|готовы? взять|договоримся|выкупите)\b',
            right,
        )
        or re.search(
            r'(?:хочу|сниму|куплю|беру|заберу|могу отдать|готов отдать|готов купить|готова купить|готовы купить|предложить|примете) (?:за|по)$',
            left,
        )
    ):
        score = max(score, 0.81)
    if re.search(
        r'\b(?:бюджет|рассчитываю|могу дать|предлагаю цену|готов заплатить|ближе к|цена будет|торг до|на руках|смогу собрать|могу собрать|готов за|выкупите за)\W*$',
        left,
    ) and not MEASURE.search(right):
        score = max(score, 0.64)
    if (
        chat.vertical == 'Realty'
        and re.search(r'(?:сейчас |только )?(?:у меня |на руках )?есть\b', right)
        and money
    ):
        score = max(score, 0.58)
    if (
        chat.vertical == 'Realty'
        and re.search(r'(?:наличные|в наличке|на руках|располагаю)\W*$', left)
        and money
    ):
        score = max(score, 0.79)
    if (
        chat.vertical == 'Realty'
        and money
        and re.match(r'\W*(?:\+\s*(?:ку|комм)|в месяц|/мес|на длит)', right)
        and not OTHER.search(left)
        and 'рассроч' not in left
    ):
        score = max(score, 0.58)
    if chat.vertical == 'Services' and not small:
        if re.search(r'(?:за|по)$', left) and re.search(
            r'предложили|не бывает|раньше|мне сказали|в другой|другие|спасибо за|я делал|как у вас|не поленюсь',
            left + ' ' + right,
        ):
            return score * 0.18
        if re.search(
            r'\b(?:думал[аи]?|считал[аи]?|ожидал[аи]?|рассчитывал[аи]?) (?:в (?:район[еа]|ра[йи]не)|около|примерно|где-то)\W*$',
            left,
        ):
            score = max(score, 0.52)
        if (
            re.search(r'\b(?:на|за) (?:кажд\w+ |од[ни]\w* )?\w+\W*$', left)
            and re.search(r'(?:согласн|интересно|подойдет|готовы|устраив)', b)
            and money
        ):
            score = max(score, 0.46)
        if re.search(r'\b(?:за|по)$', left) and re.search(
            r'перепродаж|мне (?:сказали|предложили)|цену наз|выставляли|\bкупите|продана|другие|дорого',
            left + ' ' + right,
        ):
            return score * 0.2
        if re.search(
            r'\b(?:примете|отда[мт]|договорим|сделае|готов|выкуп|возьмете|заберете|предлагаю|хочу|минимум|куплю)\w*',
            left + ' ' + right,
        ) and (re.search(r'(?:за|по)\W*$', left) or re.match(r'^\W*(?:возьмете|отдам|заберете)', right)):
            score = max(score, 0.68)
        if re.search(r'\b(?:хочу по|готов отдать|планирую|по цене|цену вижу в|вижу цену|хочу за)\W*$', left):
            score = max(score, 0.74)
        if (
            re.search(r'\bза$', left)
            and score > 0.06
            and span.num >= 1000
            and not OTHER.search(left + ' ' + right)
        ):
            score = max(score, 0.38)
        if re.search(r'(?:\bза|цену|\bотдам|\bхочу|стоимость|\bдам)\W*$', left) and re.search(
            r'готов|предлож|отда[мт]|договор|сдела|хотел|мог[лу]|цена|примете|улож|возьм|можете|можно|куп[ил]|прода[юм]|бюджет',
            left + ' ' + right,
        ):
            score = max(score, 0.55)
        if re.search(
            r'(?:^|\W)(?:бюджет|расс?читыва\w*|в пределах|готов заплатить|планирую|хочу за|не более|потолок)(?:\s+(?:на|около|до))?\W*$',
            left,
        ):
            score = max(score, 0.67)
    if re.search(r'\b(?:за|до|по)$', left) and re.search(
        r'\b(?:продадите|отдадите|возьму|заберу|куплю|готов купить|выкупите)\b', right
    ):
        score = max(score, 0.84)
    return score


def comparable(raw):
    # При сравнении двух предложений учитываем масштаб (17к и 15000).
    # Выход всегда берется из самой реплики без переформатирования.
    m = re.fullmatch(r'([\d.,\s]+)(\D*)', raw.lower())
    if not m:
        return None
    digits, suffix = m.groups()
    digits = re.sub(r'\s', '', digits)
    if re.fullmatch(r'\d+[.,]\d{1,2}', digits):
        value = float(digits.replace(',', '.'))
    else:
        value = float(re.sub(r'\D', '', digits))
    if re.match(MILLION, suffix):
        value *= 1e6
    elif re.match(THOUSAND, suffix):
        value *= 1e3
    return value


def order(table, vertical):
    ranking = sorted(table.items(), key=lambda t: -t[1])
    if len(ranking) < 2:
        return ranking
    # Если покупатель несколько раз поднимал ставку, более высокая сумма
    # может быть менее уверенно распознана из-за отсутствия глагола.
    base, confidence = ranking[0]
    value = comparable(base)
    # В услугах часто обсуждают разные работы с отдельными расценками.
    if not value or vertical == 'Services':
        return ranking
    best, largest = 0, value
    for j, (raw, score) in enumerate(ranking[1:], 1):
        if score < max(LIMITS[vertical], confidence - 0.29):
            break
        other = comparable(raw)
        if not other:
            continue
        while other < value / 50 and other > 0:
            other *= 1000
        while other > value * 50:
            other /= 1000
        if largest < other <= value * 1.30 and score >= 0.40:
            best, largest = j, other
    if best:
        ranking.insert(0, ranking.pop(best))
    return ranking


def rank(chats, refs, scores):
    results = [dict() for _ in chats]
    for (idx, span), score in zip(refs, scores):
        score = adjust(chats[idx], span, score)
        table = results[idx]
        table[span.raw] = max(score, table.get(span.raw, 0))
    return [order(d, c.vertical) for d, c in zip(results, chats)]


LIMITS = dict(Goods=0.45, Transport=0.45, Realty=0.45, Services=0.32)


def choose(ranking, chats):
    return [
        best[0][0] if best and best[0][1] >= LIMITS[c.vertical] else NONE for best, c in zip(ranking, chats)
    ]


def evaluate(chats, preds):
    """Усредняем F1 по категориям. Пара NONE/NONE не входит ни в один счётчик."""
    if len(chats) != len(preds):
        raise ValueError('Число предсказаний не совпадает с числом диалогов')
    metrics = []
    for v in VERTICALS:
        pairs = [(r.target, p) for r, p in zip(chats, preds) if r.vertical == v]
        t = sum(a != NONE for a, _ in pairs)
        p = sum(b != NONE for _, b in pairs)
        c = sum(a == b != NONE for a, b in pairs)
        metrics.append(2 * c / (p + t) if p + t else 0.0)
        print(f'{v:10s} P={p:3d} T={t:3d} C={c:3d} F1={metrics[-1]:.5f}')
    print(f'Macro-F1 = {np.mean(metrics):.6f}')
    return float(np.mean(metrics))

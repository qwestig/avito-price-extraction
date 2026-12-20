"""Дополнительная проверка контекста сумм в диалогах об услугах."""

import re

from candidates import DIGITS, HIDDEN, RANGE, comparable, norm


BUDGET_QUESTION = re.compile(
    r'како\w+.{0,18}бюджет|бюджет.{0,32}(?:какой|расс?чит|улож|планир|интерес|\?)'
    r'|как\w+ (?:сумм|стоимост)\w*.{0,24}(?:готов|хот|расс?чит|улож)|на сколько расс?чит'
    r'|сколько (?:вы )?(?:предлагаете|хотели бы|готовы (?:платить|дать|заплатить))'
)
PRICE_QUESTION = re.compile(
    r'по цене что|ваш[ау] (?:крайн\w+ )?цен|как\w+ (?:у вас )?(?:будет |крайн\w+ )?цен'
    r'|цен[ау] (?:за машину|за авто|у вас)|сколько (?:вы )?хотите|за сколько.{0,18}(?:прода|отда)'
    r'|(?:минимальн|желаем|крайн)\w+ (?:цен|сумм)'
)
QUANTITY_QUESTION = re.compile(
    r'квадрат|метраж|площадь|размер|м[²2]\b|сколько (?:\w+ )?(?:человек|людей|метров|дней|лет|штук|часов)'
    r'|ширина|температур|какой вес|количество|по времени|сколько будет гостей'
)
OTHER_AMOUNT = re.compile(
    r'сколько.{0,12}скидк|штраф|задолжен|долг[аи]?\b|сумм\w* ущерба|какая (?:карта|модель)'
)
MEASURE = re.compile(
    r'^(?:кв\.?\s*м\b|метр|мм\b|см\b|минут|шт\b|кг|литр|процент|грамм|километр|м[²2]|%|человек|соток|дней|час(?:а|ов)?\b)'
)
DESIRED = re.compile(
    r'(?:желаемая(?: цена| сумма)?|лимит|надеял(?:ся|ась|ись)|я хочу|предлагаю (?:стоимость|цену)'
    r'|ориентировочная сумма|в идеале|думал[аи]?|расс?читыва\w*|сойдемся на|хотел[аи]? бы|не ниже|в пределах|закладывал[аи]?|хочу по|(?:у меня )?край(?: это)?)'
    r'(?: (?:бы|хотя бы|в районе|на|в|до|за|около|примерно|за авто|на сумму)){0,3}\W*$'
)
AGREEMENT = re.compile(
    r'^\W*(?:(?:это )?норм(?:а|ально)\b|(?:не )?сойдемся|уложи\w*|крайняя цена|и (?:он|она|они) ваш'
    r'|(?:я )?(?:бы дал|готов заплатить|готов оплатить)|поехали\b|сторгуемся|договоримся)'
)
QUOTED = re.compile(
    r'\b(?:мне (?:уже )?предл[оа]\w+|(?:все|другие|они|там|еще) (?:берут|делают|просили|просят)'
    r'|сделали|делали|заказывал[аи]?|установил[аи]?|сказали|просили|берут|покупал[аи]?|купил[аи]?|выставляли)'
    r'(?: (?:мне|уже|за|по|около|даже)){0,3}\W*$'
)
COST_INQUIRY = re.compile(
    r'что (?:у вас )?(?:входит|за)|это (?:за что|что)|какая скорость|какая (?:стоимость|цена) за'
    r'|(?:во сколько|сколько) (?:обойдется|получится)|правильно (?:ли )?понимаю|правильно понял'
)
APPROVAL = re.compile(r'\b(?:хорошо|договорились|соглас\w+|подходит|брониру\w+|давайте|запишите)\b')


NON_PRICE = re.compile(
    r'\b(?:пробег(?: на \w+)?|оплатил[аи]?|скидк[ау]|ошиб\w* на|сумма ущерба|средний чек'
    r'|госпошлин\w*|вес|метраж|превысил\w* лимит на)\W*$'
)
REJECTION = re.compile(
    r'^(?:(?:это )?(?:уже |слишком |реально )?(?:перегиб|лишнего|не осилим|не потянем|много для меня)'
    r'|(?:за (?:час|день) )?(?:я |мы )?(?:сам[аи]? |не готовы?\b))'
)
WORK_DETAILS = re.compile(r'метр|площад|м[²2]|карниз|квадрат|полотн|ширин|светильник|монтаж|покрас|натяжн')
RATE = re.compile(r'/(?:кг|км|час|мин|шт|м²|сутки)\b', re.I)


def seller_prompt(history, before):
    """Вопрос исполнителя и уточнение могут занимать несколько сообщений."""
    prompts = []
    for message in reversed(history[-3:]):
        if not message['side']:
            break
        prompts.append(norm(HIDDEN.sub(' ', message['text'])))
    return ' '.join(reversed(prompts)).strip() or before


def is_reference_price(left, right, question, recent):
    """Расценки других исполнителей и расходы по прошлым заказам."""
    if QUOTED.search(left) or re.match(r'^(?:берут|просил[аи]?|делают)\b', right):
        return True
    if re.match(r'^\W*(?:сделать |все |за \w+ )?предл(?:агают|агали|ожил[аи]?)\b', right):
        # Предложенную клиенту ставку иногда приводят как ориентир в торге.
        return not re.search(r'\bмне\b.{0,20}\bза$', left)
    if re.search(r'если не секрет', question) and not re.search(
        r'договорил|соглас|дешевле', left + ' ' + recent
    ):
        return True
    if re.search(r'\bбюджет\W*$', left) and re.search(r'пробовал|раньше|потратил|запускал|в прошлом', left):
        return True
    if re.search(r'отдам|продам', left) and re.search(
        r'распродаю|распродажа|отказали в возврате|покупала за|одним лотом', left + ' ' + recent
    ):
        return True
    return bool(re.search(r'доставк[аиу]|курьер', recent) and re.search(r'то\s*же самое за$', left))


def is_cost_question(left, right):
    if re.search(r'(?:итого|мне нужно|мне надо)', left) and re.search(r'готовить\b', right):
        return True
    if '?' not in right and '...' not in right:
        return False
    context = left + ' ' + right
    if re.search(r'бюджет\b|готов|договорим|записаться|сделаете', context):
        return False
    return bool(COST_INQUIRY.search(context) or re.search(r'получается за|модель за$', left))


def reject_amount(span, left, right, question, recent):
    """Проверяем, к чему относится сумма, прежде чем сравнивать ставки."""
    if span.unit in ('м', 'мл') or (not span.unit and MEASURE.match(right)) or NON_PRICE.search(left):
        return True
    # В ремонте потолок часто обозначает поверхность, которую надо измерить.
    if re.search(r'потолок\W*(?:ровно|высотой|около)?$', left) and (
        WORK_DETAILS.search(recent + ' ' + right) or re.search(r'итого|правильно понял', left)
    ):
        return True
    if not left and not right.strip(' .!?') and not BUDGET_QUESTION.search(question):
        if OTHER_AMOUNT.search(question) or (not span.unit and QUANTITY_QUESTION.search(question)):
            return True
    if re.search(r'кто (?:будет|согласится|захочет).{0,15}за$|слишком дорого (?:даже )?за$', left):
        return True
    if REJECTION.match(right) or is_cost_question(left, right):
        return True
    # На вопрос о бюджете покупатель может назвать обычную ставку как ориентир.
    if BUDGET_QUESTION.search(question) and (span.unit or left.endswith(('-', '–', '—'))):
        return False
    return is_reference_price(left, right, question, recent)


def agreed_rate(span, left, right, before):
    """Клиент повторил сумму исполнителя в сообщении с подтверждением."""
    if not span.unit or not APPROVAL.search(left) or re.search(r'дорого|отказ|не подходит', right):
        return False
    value = comparable(span.raw)
    return bool(value and any(comparable(m.group()) == value for m in DIGITS.finditer(before)))


def service_score(chat, span, score, context):
    """Уточняем оценку каждого кандидата перед выбором одной цены для чата."""
    if span.spelled:
        return score
    left, right, before, after = context
    messages = chat.messages
    pos = span.index
    history = messages[max(0, pos - 6) : pos]
    recent = ' '.join(norm(HIDDEN.sub(' ', m['text'])) for m in history)
    question = seller_prompt(history, before)
    if reject_amount(span, left, right, question, recent):
        return 0.0
    # Бонус за бюджет относится к верхней границе диапазона.
    if re.search(r'^(?:[-–—]|до)\s*\d', right):
        return score
    lead = RANGE.sub('', left).strip()
    standalone = not left and not right.strip(' !.?,')
    if (
        re.search(r'\bкрай(?:няя цена)?(?: это)?$', lead)
        and re.match(r'^(?:да|верно)\b', after)
        and score > 0.3
    ):
        return max(score, 0.85)
    if (
        BUDGET_QUESTION.search(before)
        and score >= 0.065
        and (standalone or re.search(r'примерно (?:на|до)|лучше|думал|хотели|есть|для начала', lead))
        and not re.match(r'\d|заказ|для |оценива', right)
    ):
        return max(score, 0.66)
    if (
        PRICE_QUESTION.search(before)
        and score >= 0.12
        and (
            standalone
            or re.search(r'минимум|край|торг|хочу|не ниже', right)
            or (not right and re.search(r'[=:.]$', left) and span.num >= 100)
        )
    ):
        return max(score, 0.56)
    if span.unit and re.search(r'(?:сейчас|теперь).{0,20}(?:по рынку|низу рынка|моя цена|отдаю|цена)$', left):
        return max(score, 0.55)
    if re.search(r'на сумму\W*$', lead) and re.search(r'предложи|привез|пригна|подобра|вариант|заказа', lead):
        return max(score, 0.62)
    if (span.unit or span.num >= 5) and score >= 0.045:
        if (DESIRED.search(lead) or AGREEMENT.match(right)) and not re.search(
            r'превыс|срок|для \d|пробег', lead[-20:]
        ):
            return max(score, 0.5 if score < 0.3 else 0.65)
        if re.search(r'предлагаю|можно|давайте|хотел', lead) and re.search(r'улож|соглас|устроит', right):
            return max(score, 0.60)
    if (
        re.search(r'\bцена\W*$', left)
        and (span.unit or span.num >= 100)
        and score > 0.10
        and (right.startswith('?') or re.search(r'оплата|безналичн', left))
        and not re.search(r'что за|у вас|указан|по объявлен', left)
    ):
        return max(score, 0.50)

    if agreed_rate(span, left, right, before):
        return max(score, 0.60)
    if score >= 0.1 and (standalone or left == 'можно') and re.search(r'\d', before):
        next_text = ''
        if pos + 1 < len(messages) and not messages[pos + 1]['side']:
            next_text = norm(messages[pos + 1]['text'])
        if (left == 'можно' and not right.strip(' .?!')) or re.match(r'^готов[аы]?\b', next_text):
            return max(score, 0.56)
    return score


def service_rate(chat, span, context):
    """Сохраняем единицу тарифа, если покупатель указал ставку или бюджет."""
    left, _, before, _ = context
    if not (BUDGET_QUESTION.search(before) or re.search(r'ставк[ау]|бюджет', left)):
        return span.raw
    text = chat.messages[span.index]['text']
    suffix = RATE.match(text[span.end :])
    return span.raw + suffix.group() if suffix else span.raw

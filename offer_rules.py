"""Уточнение смысла и границ цен в недвижимости и услугах."""

import re
from candidates import DIGITS, RANGE, comparable, norm

YEAR = re.compile(
    r'\b(?:до конца|в конце|в начале|до начала|в течение|летом|с начала|с середины|с конца)\s*$'
)
HOURS = re.compile(r'просмотр|сможете показать|посмотр|подъехать|приехать|сегодня|завтра|вечером|встреч')
EXTRA = re.compile(
    r'\b(?:залог|комисси[юя]|камисси[юя]|доплат[ау]|предоплат[ау]|коммуналк[ау]|задаток|квитанци[ияю])'
    r'(?: (?:хотябы|хотя бы|уменьшить|до|всего|можно|внести|максимум|будет|не более|составляет|снизить|около|по)){0,4}\W*$'
)
LISTED = re.compile(
    r'цен[ауы] (?:был[аи]|было|стоял[аи])|(?:был[аи]|стоял[аи]) цен[ау]|в (?:вашем )?описании цен'
    r'|в объявлении (?:стоит|указан\w*|написан\w*)|почем тогда|сейчас снима(?:ем|ю|ет)'
    r'|арендатор платит|вчера стоил|почему \w+ стоил|в объявлении написан'
)
BARTER = re.compile(
    r'^\s*\+\s*(?:автомобиль|машин[ау]|авто|мото|участок|квартир[ау]|гараж|иномарк|фоль[кс]|тойот|форд|шевроле|бмв|хенда|мерседес|ваз\b|киа\b|lada\b|vw\b)'
)
FUNDS = re.compile(
    r'(?:готов[аы]? (?:за)?платить|готов[аы]? снять|снимем|предложу|готовы? предложить|можем рассмотреть|купил[иа]? бы|я бы купил|могу собрать'
    r'|на руках|одобрено|уложиться бы|нам (?:бы )?нужно|мы ищем|в пределах|в идеале|было бы идеально|у нас есть|у нас всего|можем дать)'
    r'(?: (?:по|за|в|до|около|чуть больше|чуть меньше|примерно|в районе|не больше|максимум|сумма|наличными|маткапитала)){0,3}\W*$'
)
PROPOSAL = re.compile(
    r'^(?:это )?(?:прям )?(?:край\b|меня устраивает|это максимум|могу дать|макс(?:имум)?\b|хотя\s*бы\b'
    r'|договоримся|(?:сможете|можете) (?:оставить|отдать)|уложиться|это адекватная цена|для нас был[ао]? бы идеал'
    r'|за нал\w* устраивает|нал(?:ом|ичка)?\b|в месяц (?:сдадите|отдадите)|все включен+о.{0,8}то напишите)'
)
SEASON = re.compile(r'(?:за|на) (?:лето|зиму|сезон|первый месяц|остальные месяцы)$')
MONEY_SUFFIX = re.compile(r'^(?:\.\s*(?:тыс|тр|мл|млн|мил)\b|тис\b|ты\b|тым\b)', re.I)
RATE_SUFFIX = re.compile(r'^/\s*(?:м2|м²|кв\.?\s*м)\b', re.I)


def confirms_quote(span, left, right, before):
    """Сопоставляем уточнение размера суммы с ранее названной ценой."""
    if not (re.fullmatch(r'(?:то есть|это|правильно понимаю)[, ]*', left) and right.startswith('?')):
        return False
    amount = comparable(span.raw)
    if not amount:
        return False
    for match in DIGITS.finditer(before):
        value = comparable(match.group())
        if value and (value == amount or value * 1000 == amount or amount * 1000 == value):
            return True
    return False


def other_amount(span, left, right, before, after):
    # Календарные даты в сроке аренды часто стоят после «по» или «до».
    if re.fullmatch(r'\d{1,2}[./]\d{1,2}[./](?:\d{2}|\d{4})', span.raw) and re.search(
        r'\b(?:с|по|до)$', left
    ):
        return True
    if YEAR.search(left) and 1900 <= span.num < 2100:
        return True
    if not span.unit and re.search(r'\b(?:до|после|около|в районе|в)$', left) and HOURS.search(left):
        if 0 < span.num <= 24 or re.fullmatch(r'\d\d?[.:]\d\d', span.raw):
            return True
    if (
        span.unit == 'м'
        and (right.startswith(('2', '²')) or re.search(r'площад|метр|кабинет|высот|ширин|газел', left))
    ) or re.search('высота ворот|часа? за$|торг просить$', left):
        return True
    if EXTRA.search(left) or BARTER.search(right):
        return True
    if re.search(r'продаю за$|в обмен на$', left) and re.search(r'доплат|обмен', before + ' ' + right):
        return True
    if LISTED.search(left[-64:]) and not re.search(
        r'(?:предлагаю|готов[аы]?|бюджет|за наличные|заплачу)', left[-24:]
    ):
        return True
    if re.search(
        r'лучше.{0,26}за$|нет (?:конечно|спасибо).{0,12}за$|\bне за$|не могу платить$|если бы.{0,20}бюджет$',
        left,
    ):
        return True
    if re.match(
        r'^(?:я |мы )?(?:в гостиниц|в отел|в другом мест|лучше |поживу|продать не могут)', right
    ) or re.match(r'^(?:за что|это будет, как на фото|по-моему|если не ошибаюсь|я бы не )', right):
        return True
    if re.search(r'(?:реально|действительно|фейк).{0,18}за$', left) and re.search(r'фейк|обман|развод', left):
        return True
    if re.search(r'кв(?:адрат\w*)?\s*(?:получается )?за$', left) and (
        right.startswith('?') or re.search(r'не \d+ метр', after)
    ):
        return True
    if not left and not right.strip('?!. ') and re.search('что вас смутило|что смутило', before):
        return True
    if confirms_quote(span, left, right, before):
        return True
    return False


def realty_score(span, score, context):
    """Учитываем договорённость об аренде, в том числе сезонную ставку."""
    left, right, before, after = context
    if other_amount(span, left, right, before, after):
        return 0.0
    if not span.spelled and (span.num <= 0 or re.match(r'^([-—–]|до)\s*\d', right)):
        return score
    lead = RANGE.sub('', left).strip()
    if re.search(r'\bв сторону$', left) and re.search(r'сторону|торг', before):
        return max(score, 0.7)
    if (
        score > 0.08
        and re.search(
            r'(?:срок|длительн|месяц|аренд).{0,28}(?:будет цена|по|хотим за|сниму за|предлагаю)$', left
        )
        and not re.search(r'залог|взнос|рассроч', left)
    ):
        return max(score, 0.6)
    if not span.unit and re.search(r'по цене$', left) and right.startswith('+,-'):
        return max(score, 0.54)
    if re.search(r'готовы? платить$', left) and re.search(r'итого', right):
        return score
    if re.search(r'(?:сможем|сможет|можем|можно|готов[аы]?) договорит\w* на$', left):
        return max(score, 0.72)
    if SEASON.search(left) and re.search(r'предлаг|рассмотр|готов|снима|платить|устроит', left + ' ' + right):
        return max(score, 0.7)
    if re.match(r'^(?:это )?(?:прям )?край\b', right) and (span.unit or score > 0.1):
        return max(score, 0.76 if span.unit else 0.62)
    if (
        span.num >= 2 or (span.unit and not span.spelled) or (span.spelled and score > 0.2)
    ) and score >= 0.035:
        if (FUNDS.search(lead) or PROPOSAL.search(right)) and not re.search(
            r'^(?:гараж|комнат|участк|квартир|месяц|час|год|дн|челов|лет|нам показал|рублей за комиссию)',
            right,
        ):
            return max(score, 0.57)
        if re.search(r'хотели бы|рассмотр|согласн|сним|аренд|надумаете|заплат', lead) and re.match(
            r'^(?:снимать|скинете|сдадите|будем смотреть)', right
        ):
            return max(score, 0.59)
        if re.match(r'^(?:дадим|платим|устроит|согласен|устраивает|предложение)\b', right) and lead.endswith(
            ('по', 'за')
        ):
            return max(score, 0.55)
    if (
        re.fullmatch(r'\d{1,2}[.,]\d{3}', span.raw)
        and re.search(r'рассроч', right[:18])
        and not re.search(r'платеж|взнос|доплат', left)
    ):
        return max(score, 0.5)
    return score


def service_update(chat, span, score, context):
    """Отделяем бюджет услуги от цены, по которой клиент продаёт вещь."""
    left, right, before, after = context
    # Входящее предложение о продаже собственного товара без торга.
    if (
        len(chat.messages) <= 4
        and re.search(r'продаю|продаем|отдам за|продам за', left)
        and re.search(r'нет\b|не интересно|откаж', after)
    ):
        return 0.0
    if (
        not left
        and not right
        and re.search(r'сколько хотите', before)
        and re.fullmatch(r'(?:спасибо(?: за предложение)?|понял|понятно)[.! ]*', after)
    ):
        return 0.0
    if re.search(r'^(?:дорого|дороговато|бюджетно|мало)|я сам (?:могу|готов)', right) and not left:
        return 0.0
    if (
        span.unit
        and not right.strip(' !?.')
        and re.search(r'интересует|предложить|рассмотрите', left)
        and re.search(r'за (?:данную|эту|такую) (?:цену|сумму)', after)
    ):
        return max(score, 0.60)
    # Цена альтернативной услуги подходит при явном подтверждении оплаты.
    if left in ('', 'за') and re.search('если не секрет|за сколько нашли', before):
        if any(
            not m['side']
            and re.search(r'внес\w* предоплат|уже оплатил|уже заплатил|договорил[аи]с', norm(m['text']))
            for m in chat.messages[span.index + 1 :]
        ):
            return max(score, 0.60)
    # После отказа клиент может уточнять, что входит в цену исполнителя.
    if (
        left.endswith('за')
        and re.search('разве|какой|какая', right)
        and any(
            not m['side'] and re.search('бюджет меньше|дорого для меня|не потяну', norm(m['text']))
            for m in chat.messages[: span.index]
        )
    ):
        return 0.0
    if re.search(r'\b(?:нашел|нашла|нашли) за$', left) or re.match(r'^(?:уже )?нашел\b', right):
        if re.search('спасибо|благодарю|договорил|за всю работу', right) and not re.search(
            'дорого|но |предложите|сами', right
        ):
            return max(score, 0.48)
    return score


def refine_spelling(chat, span, price):
    text = chat.messages[span.index]['text']
    tail = text[span.end :]
    if price != span.raw or span.spelled:
        return price
    if chat.vertical in ('Goods', 'Transport') and not span.unit:
        suffix = re.match(r'(?:[хx]\s+тыс\.?\s*(?:руб)?|\.\s+т\b)', tail, re.I)
        if suffix:
            return price + suffix[0].rstrip()
        if span.num <= 99:
            prefix = re.search(r'тысяч[иу]? за $', text[: span.start], re.I)
            if prefix and not any(
                not m['side'] and re.match(re.escape(price) + r'(?!\d)', m['text'].strip())
                for m in chat.messages[span.index + 1 :]
            ):
                return text[prefix.start() : span.end]
    if chat.vertical == 'Realty':
        if span.unit in ('м', 'млн', 'мл', 'мил'):
            match = re.match(r'[ .]*\d{1,3}(?:[.,]\d{3})?\s*(?:тысяч|тыс|т)\b', tail, re.I)
            if match:
                return price + match[0]
        rate = RATE_SUFFIX.match(tail)
        if rate and span.unit:
            return price + rate[0]
        if not span.unit:
            match = MONEY_SUFFIX.match(tail)
            if match:
                return price + match[0]
        month = re.match(r' в месяц(?=\?)', tail, re.I)
        if month and re.fullmatch(r'\d{1,3}', price):
            return price + month[0]
    return price


def prefer_explicit(chat, chosen, options):
    """При повторе одной суммы учитываем её полное написание."""
    if chosen.unit or chosen.spelled or not chosen.num:
        return chosen
    for _, (confidence, other) in options.items():
        if other.index >= chosen.index or other.spelled or confidence < 0.25:
            continue
        if comparable(other.raw) != chosen.num * 1000:
            continue
        initial = norm(chat.messages[other.index]['text'][: other.start])
        final = norm(chat.messages[chosen.index]['text'])
        if re.search(r'за$|цена$|предлагаю$|предложение$|^$', initial) and re.search(
            r'предложил|торг|предлагаю|\bза\b', final
        ):
            return other
    return chosen


def other_number(chat, span, score, context):
    """Характеристики, даты, скидки и доплата за обмен."""
    left, right, before, after = context
    if (
        re.search(r'\bпробег\w*[^.;!?]*$', left[-50:])
        and re.search('тыс|км', span.unit + right[:4])
        and not re.search(r'цен|торг|забер|бюджет|готов купить|дам за', left[-24:] + ' ' + right[:30])
    ):
        return True
    if re.search(
        r'(?:скидк[ау]|уступите|скинете) процент\w*(?: на| в)?$|(?:авито|авто)[ .-]*оценк\w*(?: в районе| около| до)?$',
        left,
    ):
        return True
    if re.search(r'прилетаю|приезжаю|приеду', left[-30:]) and re.fullmatch(r'\d\d?\.\d\d', span.raw):
        return True
    if (
        not span.unit
        and span.num <= 250
        and re.search(r'полуобхват|полупояс|замер|обхват|вес|размер|рост|талии', before)
        and left in ('у меня', 'мой', 'рост')
    ):
        return True
    if re.search(r'\b(?:большегруз|размер модели|ширина|высота|возраст|толщина) *$', left):
        return True
    if re.search(
        r'(?:понимать|узнать|посмотреть|тех) что за$|почему за$|буду продавать.{0,12}за$|(?:какие|что|есть).{0,45}в наличии по$|на авито такие за$|у конкурентов.{0,28}до$|подвинулись до$',
        left,
    ):
        return True
    if re.match(
        r'^(?:вы )?(?:закупаете|смело можете продать|выставлять буду|кто-то с |это потолок для)', right
    ):
        return True
    if re.search(
        r'хотят за$|продать потом за$|могу продать .{1,75}за$|пошел бы за$|написал бы.{0,8}$|как будто$|была бы не бита',
        left,
    ):
        return True
    if re.match(r'^(?:это )?край будет *\?', right) and re.match(r'^да\b', after):
        return True
    if re.search(r'(?:^|\s)плюс$', left) and right.startswith('с меня'):
        return True
    if re.match(r'^(?:реальная цена|какого роста|вот так отдают|продаете или|дп\b)', right) or re.search(
        r'\bдп$', left
    ):
        return True
    if left.endswith('за') and re.search(r'прод[ао]ет|прада', right) and re.search('разобран|запчаст', after):
        return True
    if chat.vertical == 'Goods':
        if (
            not span.unit
            and re.search(r'про макс|pro max|айфон|iphone', left)
            and span.num in (128, 256, 512)
            and not re.search(r'тыс|бюджет|за$', left)
        ):
            return True
        if (
            re.search(r'в пределах$', left)
            and not span.unit
            and re.search('травм|вес|рост', before)
            and any(
                not m['side'] and re.search('травм|спорт|гантел|тягать|вес|штанг|зале', norm(m['text']))
                for m in chat.messages[max(0, span.index - 5) : span.index]
            )
        ):
            return True
        if left == 'есть' and right.startswith('?') and after.startswith('есть'):
            return True
        if left == 'реально' and right.startswith('?') and 'по ' + span.raw in after:
            return True
    if re.search(r'доплат|обмен', right[:55]) and re.search(r'доплат|обмен', left + ' ' + before):
        return True
    if score > 0.25 and re.search(r'доплат|давайте хотя бы|мог бы предложить', left + ' ' + right):
        history = ' '.join(norm(m['text']) for m in chat.messages[: span.index])
        if (
            'обмен' in history
            and re.search(r'доплат(?:[ауы]|ить|ой)\b', history)
            and not re.search(r'налич|без обмен|за деньги|куплю|покупк', left + ' ' + right)
        ):
            return True
    return False


def trade_score(chat, span, score, context):
    """Оцениваем встречную ставку по вопросу и ответу продавца."""
    if other_number(chat, span, score, context):
        return 0.0
    left, right, before, after = context
    if re.search('скинете|скините', right) and left == 'до' and not span.spelled:
        return max(score, 0.55)
    if re.search(
        r'(?:хотел[аи]?|мог[аул]?|я бы|бы) купил[аи]? (?:и )?за$|(?:могу заплатить|одобрен автокредит|в данный момент есть|бюджет у меня|предложение в)$',
        left,
    ) and (span.num > 0 or span.unit):
        return max(score, 0.61)
    if (
        re.search(
            r'^(?:сойдемся|поеду смотреть|только на руках|готов без вопрос|сможете отдать|не готовы его|могли б подумать)',
            right,
        )
        and score > 0.12
    ):
        return max(score, 0.58)
    if (
        re.search(r'^(?:до |в )?\d+[-–—]$', left)
        and score > 0.20
        and not right
        and (not before or re.search('цен|бюджет|готов|предлаг|стоимост|какая сумм', before))
    ):
        return max(score, 0.51)
    if re.match(r'^[хx]\s*тыс', right) and re.search(r'до \d+[-–—]$', left):
        return max(score, 0.62)
    if (
        re.search(
            r'предложить.{0,15}за$|даю прям ща$|(?:варианты|цену|цена|ночей) в районе$|в пр[ие]делах \d+[-–—]$',
            left,
        )
        and score > 0.15
    ):
        return max(score, 0.55)
    if span.num > 0 and not span.unit and not left and right.endswith('?') and score >= 0.03:
        # Короткая ставка и ответ с близкой суммой даже при смене языка общения.
        answers = [norm(m['text']) for m in chat.messages[span.index + 1 : span.index + 4] if m['side']]
        for response in answers:
            quote = re.match(r'(\d+)\s+(?:отдам|забирай|продам)', response)
            if quote and 1 < int(quote[1]) / span.num < 1.25:
                return max(score, 0.57)
    if score < 0.10 or re.match(r'^[-–—]\s*\d', right):
        return score
    if (
        re.search('не понял|не поняла|что имеете в виду', before)
        and span.unit
        and not left
        and not right.strip('.!?')
    ):
        return max(score, 0.84)
    if left == 'за' and re.search(r'продал[аи]?$', before) and re.fullmatch(r'\?+', right):
        return 0.0
    if re.search(r'ниже$', left) and re.search('не рассмотрите', right):
        return score * 0.65
    if re.search(r'\d+\s*[-–—]$', left) and re.search(r'взяли бы|купил бы', right):
        return max(score, 0.72)
    if re.match(r'^это максимальн\w* что (?:я )?могу', right):
        return max(score, 0.90)
    if (
        re.search(
            r'\b(?:думал взять|рассмотрю за|наскребу|могу наскрести|наскреб|сможем обсудить|готов выкупить)',
            right[:25],
        )
        and score > 0.16
    ):
        return max(score, 0.60)
    if re.search(
        r'предлагаем выкуп за$|бы забрал за$|тысяч[иу]? за$|наскреб(?: вот)?$|взять за$|думал взять за$', left
    ):
        return max(score, 0.58)
    if (
        re.search(r'бюджет|на какую сумму|рассчитываете|сколько есть|сколько готовы', before)
        and score > 0.17
        and (left in ('до', 'у меня', 'есть') or re.match(r'^где[- ]то', right))
    ):
        return max(score, 0.58)
    if re.match(r'^(?:не интересно за нее|маловато|это максимум|не можете\?)', right):
        return max(score, 0.73)
    if (
        re.search(r'здрав(?:ствуй|ия)', left)
        and '?' in right[:3]
        and re.search(r'маловато|мало\b|за столько|дешево', after)
    ):
        return max(score, 0.54)
    if re.search(r'интересно \d+[-–—]$', left) and right.startswith('в зависимости'):
        return max(score, 0.55)
    if re.search(r'на (?:год|месяц) по$', left) and re.search('аренд|сним', left):
        return max(score, 0.6)
    if left == 'может' and right.startswith('?') and re.search(r'\d', before):
        return max(score, 0.58)
    if not right and re.fullmatch(r'есть|на руках|у меня есть', left) and span.num >= 100 and score > 0.15:
        return max(score, 0.5)
    if re.search(r'(?:уступите|торг до)$', left) and re.match(r'^\.\s*т\b', right):
        return max(score, 0.58)
    if re.search(r'(?:дайте|отдайте).{0,18} на$', left) and score > 0.25:
        return max(score, 0.56)
    if re.search(r'за$', left) and re.match(r'^миллион\s*\d{3}', span.raw.lower()):
        return max(score, 0.86)
    return score


def compare_offers(chat, chosen, options):
    """Учитываем уточнение суммы и повторную ставку в ходе торга."""
    if chat.vertical in ('Realty', 'Services'):
        return prefer_explicit(chat, chosen, options)
    value = comparable(chosen.raw)
    if not value:
        return chosen
    text = norm(chat.messages[chosen.index]['text'])
    for other_score, other in sorted(options.values(), key=lambda x: -x[0]):
        if other.index == chosen.index or other_score < 0.25:
            continue
        amount = comparable(other.raw)
        if not amount:
            continue
        other_text = norm(chat.messages[other.index]['text'])
        if other.index < chosen.index:
            if (
                other.unit
                and not chosen.unit
                and amount in (value * 1000, value * 1e6)
                and other_score >= 0.33
                and (
                    re.search('бюджет около|думал|на руках|только', text)
                    or (len(text) <= 18 and len(other_text) <= 20)
                )
            ):
                return other
            if (
                amount > value
                and amount <= 2.5 * value
                and other_score > 0.58
                and re.search('с собой|сегодня только', text)
                and re.search('торг|куплю|заберу', other_text)
            ):
                return other
        if other.index > chosen.index:
            if (
                other.raw.endswith(('$', '€', '₽'))
                and other.unit == chosen.unit
                and amount == 1000 * value
                and other_text == other.raw.lower()
            ):
                return other
            if (
                amount == 1000 * value
                and re.search('млн|миллион', other.raw, re.I)
                and re.search(r'\d+\s*[-–—]\s*\d+', text)
            ):
                return other
            if other_text == other.raw.lower() and not other.unit and 1 < amount / value <= 1.15:
                prev = chat.messages[other.index - 1]
                if prev['side'] and re.search('забирайте|отдам|приезжайте', norm(prev['text'])):
                    return other
    return chosen


def revise_score(chat, span, score, context):
    if chat.vertical == 'Realty':
        return realty_score(span, score, context)
    if chat.vertical == 'Services':
        return service_update(chat, span, score, context)
    return trade_score(chat, span, score, context)

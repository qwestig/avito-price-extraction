"""Проверки на искусственных данных. Исходные CSV и обучение не требуются."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import baseline as base
import solve


def example(text, *, vertical='Goods', key='0007', seller=False):
    return base.Chat(key, vertical, [{'side': seller, 'text': text}], None)


class ExtractionTests(unittest.TestCase):
    def test_seller_is_not_a_candidate(self):
        chat = example('Итог 18 347 ₽', seller=True)
        self.assertEqual(list(base.extract(chat)), [])
        self.assertEqual(solve.select_prices([chat], [], [], solve.LIMITS), ['NONE'])

    def test_rent_suffix(self):
        chat = example('Бюджет 63.700 руб/мес.', vertical='Realty')
        refs, _, _ = base.dataset([chat])
        self.assertEqual(refs[0][1].raw, '63.700 руб')
        self.assertEqual(solve.select_prices([chat], refs, [0.9], solve.LIMITS), ['63.700 руб/мес'])

    def test_second_offer(self):
        chat = example('Заберу за 14к')
        chat.messages.append({'side': False, 'text': 'Максимум 15 500 ₽'})
        refs, _, _ = base.dataset([chat])
        self.assertEqual(solve.select_prices([chat], refs, [0.87, 0.81], solve.LIMITS), ['15 500 ₽'])

    def test_csv_format(self):
        chat = example('Возьму оба набора за 17,3К?')
        refs, _, _ = base.dataset([chat])
        price = solve.select_prices([chat], refs, [0.95], solve.LIMITS)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            path = Path(folder) / 'answer.csv'
            solve.write_csv(path, [chat], price)
            with path.open(encoding='utf-8', newline='') as file:
                self.assertEqual(list(csv.reader(file)), [['chat_id', 'target_price'], ['0007', '17,3К']])
            with self.assertRaises(ValueError):
                solve.write_csv(path, [chat], ['17300'])
            with self.assertRaises(ValueError):
                solve.write_csv(path, [chat, chat], price * 2)


class ServiceTests(unittest.TestCase):
    def select(self, messages, scores, *, refine=True):
        chat = base.Chat('example', 'Services', messages, None)
        refs, _, _ = base.dataset([chat])
        self.assertEqual(len(refs), len(scores))
        return solve.select_prices([chat], refs, scores, solve.LIMITS, refine_services=refine)[0]

    def test_quantity_question_across_messages(self):
        messages = [
            {'side': True, 'text': 'Какая площадь стен в мастерской?'},
            {'side': True, 'text': 'Под какую отделку?'},
            {'side': False, 'text': '87'},
        ]
        self.assertEqual(self.select(messages, [0.58], refine=False), '87')
        self.assertEqual(self.select(messages, [0.58]), 'NONE')

    def test_value_depends_on_seller_question(self):
        messages = [
            {'side': True, 'text': 'Какой бюджет заложили на перевозку?'},
            {'side': False, 'text': '370₽/кг'},
        ]
        self.assertEqual(self.select(messages, [0.4]), '370₽/кг')
        messages[0]['text'] = 'На сколько хотите скидку?'
        messages[1]['text'] = '370₽'
        self.assertEqual(self.select(messages, [0.65]), 'NONE')

    def test_explicit_budget_after_other_estimate(self):
        messages = [
            {'side': False, 'text': 'Другие берут 8500'},
            {'side': False, 'text': 'Думаю, 6400 это нормально'},
        ]
        self.assertEqual(self.select(messages, [0.6, 0.22]), '6400')

    def test_counteroffer_with_abbreviated_unit_prefix(self):
        messages = [{'side': False, 'text': 'За 5300 сможем оформить заказ на монтаж?'}]
        self.assertEqual(self.select(messages, [0.82]), '5300')

    def test_budget_range_in_reply(self):
        messages = [
            {'side': True, 'text': 'В какую стоимость хотели уложиться?'},
            {'side': False, 'text': 'Обычно за это 1700–2100 берут'},
        ]
        self.assertEqual(self.select(messages, [0.23, 0.74]), '2100')


class OfferTests(unittest.TestCase):
    def choose(self, vertical, messages, scores):
        chat = base.Chat('test', vertical, [{'side': s, 'text': t} for s, t in messages], None)
        refs, _, _ = base.dataset([chat])
        self.assertEqual(len(refs), len(scores))
        return solve.select_prices([chat], refs, scores, solve.LIMITS)[0]

    def test_seasonal_rent(self):
        bids = [(False, 'Ищем в пределах 45, готовы на лето 57, а на осень 39')]
        self.assertEqual(self.choose('Realty', bids, [0.58, 0.19, 0.1]), '57')

    def test_deposit_and_dates(self):
        messages = [(False, 'Нужна аренда с 12.04.27 по 15.05.27. Залог максимум 8500')]
        self.assertEqual(self.choose('Realty', messages, [0.01, 0.56, 0.61]), 'NONE')

    def test_confirmation_of_seller_quote(self):
        messages = [(True, 'Хочу 3420'), (False, 'Это 3 420 000?')]
        self.assertEqual(self.choose('Realty', messages, [0.6]), 'NONE')

    def test_compound_price_preserves_spelling(self):
        self.assertEqual(self.choose('Realty', [(False, 'Могу собрать 3м.7т')], [0.19, 0.1]), '3м.7т')

    def test_repeated_amount(self):
        messages = [(False, 'Предлагаю за 138000'), (True, 'Сколько?'), (False, 'За 138, возможен торг')]
        self.assertEqual(self.choose('Services', messages, [0.3, 0.65]), '138000')

    def test_mileage_and_bid(self):
        messages = [(False, 'Пробег в пределах 80-90 тыс'), (False, 'Пробег большой, 570тыс нормальная цена')]
        self.assertEqual(self.choose('Transport', messages, [0.1, 0.68, 0.5]), '570тыс')

    def test_discount_percent(self):
        self.assertEqual(self.choose('Goods', [(False, 'Скидку процентов в 12 сделаете?')], [0.6]), 'NONE')


class EvaluationTests(unittest.TestCase):
    def test_groups_keep_duplicates_together(self):
        rows = [example(f'Метка {k}', key=str(k)) for k in range(10)]
        rows.append(example('Метка 2', key='3'))
        folds = solve.build_groups(rows)
        self.assertEqual(folds[2], folds[3])
        self.assertEqual(folds[2], folds[-1])
        self.assertEqual(len(set(folds)), 5)

    def test_exact_macro_f1(self):
        # В Goods один точный ответ, один лишний, один неточный, один пропуск.
        pairs = [('13к', '13к'), ('NONE', '5'), ('8к', '8000'), ('9', 'NONE'), ('NONE', 'NONE')]
        rows = [base.Chat(str(i), 'Goods', [], y) for i, (y, _) in enumerate(pairs)]
        predictions = [p for _, p in pairs]
        for vertical in ('Services', 'Transport', 'Realty'):
            rows.append(base.Chat(vertical, vertical, [], '17'))
            predictions.append('17')
        with redirect_stdout(io.StringIO()):
            score = base.evaluate(rows, predictions)
        self.assertAlmostEqual(score, (1 / 3 + 1 + 1 + 1) / 4)


if __name__ == '__main__':
    unittest.main()

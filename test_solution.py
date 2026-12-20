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
        chat = example('Могу предложить 17,3К?')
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

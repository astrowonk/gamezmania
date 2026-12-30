from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from gamezmania import Gamezmania
from predictions import COLS_TRAIN, PredictBid, _infer_deck_counts


class DeckCountTests(unittest.TestCase):
    def test_partial_and_full_decks_across_games(self):
        scores = pd.DataFrame({
            'unique_hash': ['short', 'short', 'full', 'full', 'double', 'double'],
            'round': [1, 2, 1, 1, 1, 1],
            'total_cards': [20, 20, 26, 26, 26, 27],
        })
        # The same card in different rounds does not imply a second deck.
        rounds = pd.DataFrame({
            'unique_hash': ['short', 'short', 'full', 'double'],
            'round': [1, 2, 1, 1],
            'card_suit': ['clubs'] * 4,
            'card_rank': ['ace'] * 4,
        })
        self.assertEqual(
            _infer_deck_counts(scores, rounds).to_dict(),
            {'short': 1, 'full': 1, 'double': 2},
        )


class BidFeatureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        db = str(Path(directory.name) / 'test.db')
        root = Path(__file__).parent
        Gamezmania(db_name=db, filename=str(root / 'game.json')).upload_to_sql()
        with closing(sqlite3.connect(db)) as conn:
            conn.execute('CREATE TABLE player_names (player_id TEXT, player_name TEXT)')
            conn.executescript((root / 'create_views.sql').read_text())
        self.model = PredictBid(db)

    def test_two_decks_with_undealt_cards(self):
        # The largest round deals 17 cards to each of six players.
        data = self.model.final_training
        self.assertEqual(len(data), 84)
        self.assertEqual(set(data['n_decks']), {2})

    def test_sparse_round_counts_singletons_and_has_all_features(self):
        # Round 1 has repeated cards, but only 24 cards in total.
        self.model.df_rounds = self.model.df_rounds.query('round == 1')
        self.model.df_scores = self.model.df_scores.query('round == 1')
        self.model.prep_data()
        data = self.model.final_training
        self.assertEqual(data[COLS_TRAIN].shape, (6, len(COLS_TRAIN)))
        self.assertEqual(set(data['n_decks']), {2})
        self.assertTrue((data['singles_ace'] == 0).all())
        self.assertEqual(data.filter(like='singles_').max().max(), 2)

    def test_no_singletons(self):
        self.model.df_rounds = self.model.df_rounds.query('round == 13')
        self.model.df_scores = self.model.df_scores.query('round == 13')
        self.model.prep_data()
        singles = self.model.final_training[COLS_TRAIN].filter(like='singles_')
        self.assertEqual(singles.shape, (6, 13))
        self.assertTrue((singles == 0).all().all())

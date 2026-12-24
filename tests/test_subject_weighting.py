"""Independent paired subject weighting oracle."""
from fractions import Fraction
import unittest
from graphite_field.subject_transfer import subject_composition

LABELS=("seen_nearest","unseen_nearest","seen_majority","unseen_majority")
def row(subject,seen,unseen):
    result={"subject":subject}
    for label in LABELS:
        result[label+"_intersection"]=seen if label.startswith("seen") else unseen
        result[label+"_union"]=10
    return result

class SubjectCompositionTests(unittest.TestCase):
    def test_imbalanced_recipe_counts_and_paired_gaps(self):
        rows=[row("a",9,3)]*9+[row("b",7,6)]
        x=subject_composition(rows)
        self.assertEqual(x["subjects"]["a"]["recipes"],9)
        self.assertEqual(x["subjects"]["b"]["recipes"],1)
        for name in LABELS:
            expected=Fraction(9 if name.startswith("seen") else 3,10)
            other=Fraction(7 if name.startswith("seen") else 6,10)
            self.assertEqual(x["recipe_weighted"][name],float((9*expected+other)/10))
            self.assertEqual(x["subject_equal"][name],float((expected+other)/2))
        self.assertAlmostEqual(x["paired_nearest_gap"]["recipe_weighted"],.55)
        self.assertAlmostEqual(x["paired_nearest_gap"]["subject_equal"],.35)
    def test_empty_support_not_zero(self):
        x=subject_composition([])
        self.assertIsNone(x["subject_equal"]["seen_nearest"])
        self.assertIsNone(x["paired_nearest_gap"]["subject_equal"])

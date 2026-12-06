import unittest
from financial_rag_v3.phase4.qa_control import Claim, validate_claim

PACKET={'citations':{'C1':{'citation_id':'C1','evidence_id':'e1','can_deliver_amount':True}},
        'groups':[{'group_id':'G1','citations':['C1'],'items':[{
            'evidence_id':'e1','channel':'fact','can_deliver_amount':True,'roles':['value'],
            'text':'[fact:x | p1 | financial_fact | 千元]\ncompany=BYD; period=duration:2025-01-01/2025-12-31; '
                   'scope=consolidated; metric=营业收入; value=803,964,958; unit=千元; currency=CNY'}]}]}

class QAValidationTest(unittest.TestCase):
    def test_correct_fact(self):
        c=Claim('c','fact','营业收入','duration:2025-01-01/2025-12-31','consolidated','803,964,958','千元','C1')
        self.assertEqual(validate_claim(c,PACKET)['status'],'verified')

    def test_wrong_value(self):
        c=Claim('c','fact','营业收入','duration:2025-01-01/2025-12-31','consolidated','1','千元','C1')
        self.assertEqual(validate_claim(c,PACKET)['status'],'rejected')

    def test_wrong_period(self):
        c=Claim('c','fact','营业收入','duration:2024-01-01/2024-12-31','consolidated','803,964,958','千元','C1')
        self.assertEqual(validate_claim(c,PACKET)['status'],'rejected')

    def test_missing_citation(self):
        c=Claim('c','fact','营业收入','duration:2025-01-01/2025-12-31','consolidated','803,964,958','千元','NOPE')
        self.assertEqual(validate_claim(c,PACKET)['status'],'rejected')

    def test_document_not_fact(self):
        c=Claim('c','document_amount','营业收入','','','803,964,958','元','C1')
        self.assertEqual(validate_claim(c,PACKET)['status'],'rejected')

if __name__=='__main__':
    unittest.main()

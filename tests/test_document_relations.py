import unittest

from financial_report_rag.processing.document_relations import (
    candidate_id, make_candidate, validate_predictions, build_structures,
)


def element(id_, kind, text, *, row=None, col=None, table=None, header=False, col_span=1):
    return dict(element_id=id_, document_id='report', element_type=kind, raw_text=text,
                physical_page=1, bbox=None, reading_order=0, parent_id=table,
                row_index=row, column_index=col, row_span=1, column_span=col_span,
                flags={'column_header': header}, source_ref={'object_ref': id_})


class RelationTest(unittest.TestCase):
    def setUp(self):
        self.elements = {e['element_id']: e for e in [
            element('table', 'TableFragment', None),
            element('metric', 'TableCell', '资产（元）', row=2, col=0, table='table'),
            element('noise', 'TableCell', '32,350.19', row=0, col=1, table='table', header=True),
            element('period', 'TableCell', '2024 年末', row=1, col=1, table='table'),
            element('value', 'TableCell', '123,456.00', row=2, col=1, table='table'),
        ]}

    def prediction(self, kind, source, target):
        candidate = make_candidate(kind, self.elements[source], self.elements[target])
        return {**candidate, 'decision': 'positive', 'validation_status': 'proposed',
                'evidence_refs': [source, target], 'reason_codes': []}

    def test_valid_geometry_cannot_turn_numeric_values_into_period_headers(self):
        bad = self.prediction('column_header_of', 'noise', 'value')
        good = self.prediction('column_header_of', 'period', 'value')
        results = validate_predictions([bad, good], self.elements)
        self.assertEqual([r['validation_status'] for r in results], ['rejected', 'accepted'])
        self.assertEqual(bad['validation_status'], 'proposed')

    def test_missing_evidence_is_a_technical_error(self):
        prediction = self.prediction('column_header_of', 'period', 'value')
        prediction['evidence_refs'] = ['no-such-source']
        result, = validate_predictions([prediction], self.elements)
        self.assertEqual(result['validation_status'], 'unresolved')
        self.assertEqual(result['technical_error'], 'evidence_not_found')
        self.assertEqual(result['decision'], 'positive')

    def test_reconstruction_references_only_accepted_source_edges(self):
        predictions = [self.prediction('row_label_of', 'metric', 'value'),
                       self.prediction('column_header_of', 'period', 'value'),
                       self.prediction('unit_applies_to', 'metric', 'value')]
        result = build_structures(self.elements, validate_predictions(predictions, self.elements))
        binding = next(b for table in result['logical_tables'] for b in table['bindings']
                       if b['cell_id'] == 'value')
        self.assertEqual(binding['value_raw'], '123,456.00')
        self.assertEqual(binding['row_label_id'], 'metric')
        self.assertEqual(binding['header_path'], ['period'])
        self.assertEqual(binding['unit_ids'], ['metric'])
        self.assertEqual(binding['relation_ids'][0],candidate_id('row_label_of','metric','value'))


if __name__ == '__main__':
    unittest.main()

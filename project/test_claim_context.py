import unittest

from claim_context import (
    is_safe_list_item,
    restore_list_context,
)


class TestGrammaticalSafeguards(unittest.TestCase):

    def test_valid_list_items(self):

        items = [
            "Automation",
            "Machine learning and artificial intelligence",
            "Data analysis and scientific computing",
            "Web development with frameworks like Django and Flask",
            "Automation and scripting",
            "Data visualization and graphics",
            "Building scalable applications",
            "Processing large datasets",
        ]

        for item in items:
            with self.subTest(item=item):
                self.assertTrue(is_safe_list_item(item))

    def test_invalid_list_items(self):

        items = [
            "Developers can build applications.",
            "Python supports automation.",
            "Not recommended for this task",
            "It is easy to learn",
            "",
        ]

        for item in items:
            with self.subTest(item=item):
                self.assertFalse(is_safe_list_item(item))


class TestContextRestoration(unittest.TestCase):

    def test_normal_bullet_list(self):

        answer = (
            "Python is commonly used for:\n"
            "* Automation\n"
            "* Machine learning"
        )

        expected = (
            "Python is commonly used for Automation.\n"
            "Python is commonly used for Machine learning."
        )

        self.assertEqual(
            restore_list_context(answer).strip(),
            expected,
        )

    def test_ambiguous_list(self):

        answer = (
            "Python is commonly used for:\n"
            "* Automation\n"
            "* Developers can build applications."
        )

        self.assertEqual(
            restore_list_context(answer),
            answer,
        )

    def test_numbered_list(self):

        answer = (
            "Python is used for:\n"
            "1. Automation\n"
            "2. Scripting"
        )

        expected = (
            "Python is used for Automation.\n"
            "Python is used for Scripting."
        )

        self.assertEqual(
            restore_list_context(answer).strip(),
            expected,
        )

    def test_unicode_bullets(self):

        answer = (
            "Python is used for:\n"
            "\u2022 Automation\n"
            "\u2022 Scripting"
        )

        expected = (
            "Python is used for Automation.\n"
            "Python is used for Scripting."
        )

        self.assertEqual(
            restore_list_context(answer).strip(),
            expected,
        )

    def test_unrelated_heading(self):

        answer = (
            "Python features:\n"
            "* Simple syntax\n"
            "* Dynamic typing"
        )

        self.assertEqual(
            restore_list_context(answer),
            answer,
        )

    def test_normal_paragraph(self):

        answer = (
            "Python supports automation.\n"
            "Python is a programming language."
        )

        self.assertEqual(
            restore_list_context(answer),
            answer,
        )

    def test_intro_without_bullets(self):

        answer = (
            "Python is commonly used for:\n"
            "Automation and scripting."
        )

        self.assertEqual(
            restore_list_context(answer),
            answer,
        )

    def test_multiple_independent_lists(self):

        answer = (
            "Python is used for:\n"
            "* Automation\n"
            "* Scripting\n\n"
            "Java is used for:\n"
            "* Enterprise development\n"
            "* Web applications"
        )

        expected = (
            "Python is used for Automation.\n"
            "Python is used for Scripting.\n\n"
            "Java is used for Enterprise development.\n"
            "Java is used for Web applications."
        )

        self.assertEqual(
            restore_list_context(answer).strip(),
            expected,
        )

    def test_negation_preservation(self):

        answer = (
            "Python is not used for:\n"
            "* This particular task"
        )

        self.assertEqual(
            restore_list_context(answer),
            answer,
        )

    def test_surrounding_paragraphs(self):

        answer = (
            "Python is a programming language.\n\n"
            "Python is used for:\n"
            "* Automation\n\n"
            "Python supports multiple paradigms."
        )

        expected = (
            "Python is a programming language.\n\n"
            "Python is used for Automation.\n\n"
            "Python supports multiple paradigms."
        )

        self.assertEqual(
            restore_list_context(answer).strip(),
            expected,
        )

    def test_empty_input(self):

        self.assertEqual(
            restore_list_context(""),
            "",
        )

    def test_invalid_input(self):

        with self.assertRaises(TypeError):
            restore_list_context(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
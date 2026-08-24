questions = [

    # ============================================================
    # CATEGORY A — SINGLE-BOOK LOOKUP
    # ============================================================

    {
        "question": "What does Rework say about productivity?",
        "category": "single_book",
        "expected_books": ["Rework"]
    },


    # ============================================================
    # CATEGORY B — MULTI-BOOK PERSPECTIVES
    # ============================================================

    {
        "question": "What do the books in my library say about long-term planning?",
        "category": "multi_book",
        "expected_books": None
    },

    {
        "question": "What do different authors in my library say about planning for the future?",
        "category": "multi_book",
        "expected_books": None
    },

    {
        "question": "Where do the authors agree and disagree about long-term planning?",
        "category": "comparison",
        "expected_books": None
    },

    {
        "question": "What do these books teach about discipline?",
        "category": "multi_book",
        "expected_books": [
            "The Law of Success In Sixteen Lessons",
            "Sulk or Seize"
        ]
    },


    # ============================================================
    # CATEGORY C — BOOK INFERENCE
    # ============================================================

    {
        "question": "Which book would most strongly argue against excessive planning?",
        "category": "book_inference",
        "expected_books": ["Rework"]
    },


    # ============================================================
    # CATEGORY D — OUT OF SCOPE
    # ============================================================

    {
        "question": "How do I cook chicken biryani?",
        "category": "out_of_scope",
        "expected_books": []
    },

    {
        "question": "Who won the FIFA World Cup 2022?",
        "category": "out_of_scope",
        "expected_books": []
    },


    # ============================================================
    # CATEGORY E — AMBIGUOUS
    # ============================================================

    {
        "question": "What is success?",
        "category": "ambiguous",
        "expected_books": None
    },


    # ============================================================
    # CATEGORY F — COMPLEX / MULTI-CONCEPT
    # ============================================================

    {
        "question": (
            "I read somewhere that success is the result of "
            "consistent effort and hard work, but in my neighbors "
            "there are many consistent average workers. I don't "
            "think they are successful. How do the book authors "
            "argue on this topic? What if the definition of success "
            "has been missing something? How come some people get "
            "successful with so little effort while others struggle "
            "throughout their life?"
        ),
        "category": "complex_multi_concept",
        "expected_books": None
    }
]
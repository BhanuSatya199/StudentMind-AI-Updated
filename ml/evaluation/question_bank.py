"""Verified, matched-difficulty Pre-Test / Post-Test question bank for human evaluation.

NOTE:
    All items in this bank are deterministic, manually authored CS assessment items
    with verified answer keys. No LLM or generative AI is used to create questions or
    grade responses. Each topic provides 5 pre-test items and 5 equivalent post-test
    items (20 points each, 100 total) aligned to the same learning objectives.
"""

from __future__ import annotations

from typing import Any, Dict, List

QUESTION_BANK: Dict[str, Dict[str, Any]] = {
    "dbms_normalization": {
        "topic_id": "dbms_normalization",
        "subject": "Database Management Systems",
        "topic": "Normalization & SQL",
        "points_per_question": 20,
        "pre_test": [
            {
                "id": "DB-PRE-1",
                "prompt": "Which normal form removes partial dependencies on a composite primary key?",
                "options": ["1NF", "2NF", "3NF", "BCNF"],
                "correct_index": 1,
                "learning_objective": "Identify functional dependency elimination rules",
            },
            {
                "id": "DB-PRE-2",
                "prompt": "Which SQL clause filters grouped rows AFTER aggregation?",
                "options": ["WHERE", "HAVING", "ORDER BY", "GROUP BY"],
                "correct_index": 1,
                "learning_objective": "Distinguish row-level and group-level filtering in SQL",
            },
            {
                "id": "DB-PRE-3",
                "prompt": "A relation in 2NF with a transitive dependency A -> B -> C (where A is the key) violates:",
                "options": ["1NF", "2NF", "3NF", "4NF"],
                "correct_index": 2,
                "learning_objective": "Recognize transitive dependencies",
            },
            {
                "id": "DB-PRE-4",
                "prompt": "Which JOIN returns all rows from the left table and matched rows from the right table?",
                "options": ["INNER JOIN", "LEFT OUTER JOIN", "RIGHT OUTER JOIN", "CROSS JOIN"],
                "correct_index": 1,
                "learning_objective": "Apply relational join semantics",
            },
            {
                "id": "DB-PRE-5",
                "prompt": "Which ACID property ensures a committed transaction survives a system crash?",
                "options": ["Atomicity", "Consistency", "Isolation", "Durability"],
                "correct_index": 3,
                "learning_objective": "Understand transaction ACID guarantees",
            },
        ],
        "post_test": [
            {
                "id": "DB-POST-1",
                "prompt": "When a non-prime attribute depends on only part of a composite candidate key, the table fails:",
                "options": ["1NF", "2NF", "3NF", "5NF"],
                "correct_index": 1,
                "learning_objective": "Identify functional dependency elimination rules",
            },
            {
                "id": "DB-POST-2",
                "prompt": "To show only departments whose COUNT(*) exceeds 5, which clause must be used?",
                "options": ["WHERE COUNT(*) > 5", "HAVING COUNT(*) > 5", "DISTINCT COUNT(*) > 5", "FILTER COUNT(*) > 5"],
                "correct_index": 1,
                "learning_objective": "Distinguish row-level and group-level filtering in SQL",
            },
            {
                "id": "DB-POST-3",
                "prompt": "If StudentID -> DeptID and DeptID -> DeptName exist in one table, removing the transitive dependency achieves:",
                "options": ["1NF", "2NF", "3NF", "0NF"],
                "correct_index": 2,
                "learning_objective": "Recognize transitive dependencies",
            },
            {
                "id": "DB-POST-4",
                "prompt": "Which JOIN keeps unmatched tuples from the first table with NULL values for the second table?",
                "options": ["INNER JOIN", "LEFT OUTER JOIN", "RIGHT OUTER JOIN", "NATURAL INNER JOIN"],
                "correct_index": 1,
                "learning_objective": "Apply relational join semantics",
            },
            {
                "id": "DB-POST-5",
                "prompt": "Writing committed changes to non-volatile logs so they persist after power loss satisfies:",
                "options": ["Atomicity", "Consistency", "Isolation", "Durability"],
                "correct_index": 3,
                "learning_objective": "Understand transaction ACID guarantees",
            },
        ],
    },
    "dsa_trees_recursion": {
        "topic_id": "dsa_trees_recursion",
        "subject": "Data Structures & Algorithms",
        "topic": "Trees & Recursion",
        "points_per_question": 20,
        "pre_test": [
            {
                "id": "DS-PRE-1",
                "prompt": "Which traversal of a Binary Search Tree produces keys in sorted ascending order?",
                "options": ["Preorder", "Inorder", "Postorder", "Level-order"],
                "correct_index": 1,
                "learning_objective": "BST traversal properties",
            },
            {
                "id": "DS-PRE-2",
                "prompt": "What is the average-case search time complexity in a balanced BST with n nodes?",
                "options": ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
                "correct_index": 1,
                "learning_objective": "Asymptotic search complexity",
            },
            {
                "id": "DS-PRE-3",
                "prompt": "Every terminating recursive function requires at least one:",
                "options": ["Global variable", "Base case", "For loop", "Hash map"],
                "correct_index": 1,
                "learning_objective": "Recursion termination",
            },
            {
                "id": "DS-PRE-4",
                "prompt": "The maximum number of nodes at level L (root at level 0) in a binary tree is:",
                "options": ["L", "2L", "2^L", "2^(L+1)"],
                "correct_index": 2,
                "learning_objective": "Binary tree structural bounds",
            },
            {
                "id": "DS-PRE-5",
                "prompt": "Which data structure underlies recursive function call frames?",
                "options": ["Queue", "Stack", "Heap", "Graph"],
                "correct_index": 1,
                "learning_objective": "Call-stack mechanics",
            },
        ],
        "post_test": [
            {
                "id": "DS-POST-1",
                "prompt": "To print all elements of a valid BST from smallest to largest, traverse in:",
                "options": ["Preorder", "Inorder", "Postorder", "Breadth-first order"],
                "correct_index": 1,
                "learning_objective": "BST traversal properties",
            },
            {
                "id": "DS-POST-2",
                "prompt": "Searching an AVL tree containing n keys takes worst-case time:",
                "options": ["O(1)", "O(log n)", "O(n)", "O(n^2)"],
                "correct_index": 1,
                "learning_objective": "Asymptotic search complexity",
            },
            {
                "id": "DS-POST-3",
                "prompt": "Missing what component causes infinite recursion and stack overflow?",
                "options": ["Base case", "Switch statement", "Pointer cast", "Dynamic array"],
                "correct_index": 0,
                "learning_objective": "Recursion termination",
            },
            {
                "id": "DS-POST-4",
                "prompt": "A binary tree at depth 3 (root at depth 0) can hold at most how many nodes on that level?",
                "options": ["3", "6", "8", "16"],
                "correct_index": 2,
                "learning_objective": "Binary tree structural bounds",
            },
            {
                "id": "DS-POST-5",
                "prompt": "Local variables and return addresses of recursive calls are pushed onto a:",
                "options": ["FIFO Queue", "LIFO Stack", "Priority Heap", "Linked Ring"],
                "correct_index": 1,
                "learning_objective": "Call-stack mechanics",
            },
        ],
    },
    "os_scheduling_deadlocks": {
        "topic_id": "os_scheduling_deadlocks",
        "subject": "Operating Systems",
        "topic": "Scheduling & Deadlocks",
        "points_per_question": 20,
        "pre_test": [
            {
                "id": "OS-PRE-1",
                "prompt": "Which scheduling algorithm minimizes average waiting time for non-preemptive jobs?",
                "options": ["FCFS", "SJF", "Round Robin", "Random"],
                "correct_index": 1,
                "learning_objective": "CPU scheduling optimality",
            },
            {
                "id": "OS-PRE-2",
                "prompt": "Which of the following is NOT one of Coffman's four deadlock conditions?",
                "options": ["Mutual Exclusion", "Hold and Wait", "Preemption", "Circular Wait"],
                "correct_index": 2,
                "learning_objective": "Deadlock necessary conditions",
            },
            {
                "id": "OS-PRE-3",
                "prompt": "Banker's Algorithm is used for deadlock:",
                "options": ["Detection only", "Avoidance", "Recovery by reboot", "Starvation"],
                "correct_index": 1,
                "learning_objective": "Deadlock handling strategies",
            },
            {
                "id": "OS-PRE-4",
                "prompt": "In Round Robin scheduling, a very large time quantum makes it behave like:",
                "options": ["SJF", "FCFS", "LIFO", "Priority Preemptive"],
                "correct_index": 1,
                "learning_objective": "Round Robin quantum behavior",
            },
            {
                "id": "OS-PRE-5",
                "prompt": "A mutex lock primarily enforces which synchronization property?",
                "options": ["Mutual Exclusion", "Throughput maximization", "Paging", "Spooling"],
                "correct_index": 0,
                "learning_objective": "Process synchronization",
            },
        ],
        "post_test": [
            {
                "id": "OS-POST-1",
                "prompt": "If all burst times are known in advance, which non-preemptive policy gives minimum average wait time?",
                "options": ["FCFS", "Shortest Job First", "Priority Aging", "LIFO"],
                "correct_index": 1,
                "learning_objective": "CPU scheduling optimality",
            },
            {
                "id": "OS-POST-2",
                "prompt": "Allowing the OS to forcibly reclaim a resource breaks which deadlock condition?",
                "options": ["Mutual Exclusion", "Hold and Wait", "No Preemption", "Circular Wait"],
                "correct_index": 2,
                "learning_objective": "Deadlock necessary conditions",
            },
            {
                "id": "OS-POST-3",
                "prompt": "Checking for a safe sequence before granting resource requests is performed by:",
                "options": ["Banker's Algorithm", "Belady's Algorithm", "LRU Paging", "FCFS"],
                "correct_index": 0,
                "learning_objective": "Deadlock handling strategies",
            },
            {
                "id": "OS-POST-4",
                "prompt": "As the Round Robin time slice approaches infinity, scheduling degenerates into:",
                "options": ["SRTF", "FCFS", "Multilevel Feedback", "SJF"],
                "correct_index": 1,
                "learning_objective": "Round Robin quantum behavior",
            },
            {
                "id": "OS-POST-5",
                "prompt": "Ensuring only one thread enters a critical section at a time is called:",
                "options": ["Mutual Exclusion", "Fragmentation", "Thrashing", "Swapping"],
                "correct_index": 0,
                "learning_objective": "Process synchronization",
            },
        ],
    },
}


def get_public_question_bank() -> List[Dict[str, Any]]:
    """Return question bank WITHOUT answer keys for student-facing assessment forms."""
    public_topics: List[Dict[str, Any]] = []
    for topic in QUESTION_BANK.values():
        public_topics.append(
            {
                "topic_id": topic["topic_id"],
                "subject": topic["subject"],
                "topic": topic["topic"],
                "points_per_question": topic["points_per_question"],
                "pre_test": [
                    {
                        "id": q["id"],
                        "prompt": q["prompt"],
                        "options": q["options"],
                        "learning_objective": q["learning_objective"],
                    }
                    for q in topic["pre_test"]
                ],
                "post_test": [
                    {
                        "id": q["id"],
                        "prompt": q["prompt"],
                        "options": q["options"],
                        "learning_objective": q["learning_objective"],
                    }
                    for q in topic["post_test"]
                ],
            }
        )
    return public_topics


def grade_assessment(topic_id: str, phase: str, answers: Dict[str, int]) -> Dict[str, Any]:
    """Deterministically grade a pre-test or post-test submission against verified keys."""
    if topic_id not in QUESTION_BANK:
        raise ValueError(f"Unknown topic_id '{topic_id}'. Valid options: {list(QUESTION_BANK.keys())}")
    if phase not in ("pre_test", "post_test"):
        raise ValueError("phase must be 'pre_test' or 'post_test'.")

    topic = QUESTION_BANK[topic_id]
    items = topic[phase]
    pts = int(topic["points_per_question"])
    correct = 0
    item_results = []
    for q in items:
        qid = q["id"]
        chosen = answers.get(qid)
        is_correct = chosen is not None and int(chosen) == int(q["correct_index"])
        if is_correct:
            correct += 1
        item_results.append(
            {
                "id": qid,
                "chosen_index": None if chosen is None else int(chosen),
                "is_correct": is_correct,
                "learning_objective": q["learning_objective"],
            }
        )
    score = round(float(correct * pts), 2)
    return {
        "score": score,
        "correct_count": correct,
        "total_questions": len(items),
        "item_results": item_results,
    }

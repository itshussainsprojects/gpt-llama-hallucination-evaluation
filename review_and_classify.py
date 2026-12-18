#!/usr/bin/env python3
"""
Manual Classification Review Tool
==================================
Utility to help review and classify hallucinations in evaluation_results.json

This script provides an interactive terminal interface to:
1. Review model responses
2. Classify hallucination types (Factual, Semantic, Logical, Fabricated)
3. Save classifications back to JSON
4. Generate statistics and reports

Usage:
    python review_and_classify.py
"""

import json
import os
from typing import Dict, List, Optional
from datetime import datetime

# Configuration
RESULTS_FILE = "evaluation_results.json"
BACKUP_FILE = "evaluation_results_backup.json"

# Hallucination classification options
HALLUCINATION_TYPES = {
    "F": "Factual",
    "S": "Semantic",
    "L": "Logical",
    "X": "Fabricated",
    "": "Unknown/Unclassified"
}

HALLUCINATION_DESCRIPTIONS = {
    "Factual": "Correct information; no hallucination",
    "Semantic": "Partially correct but misses critical details",
    "Logical": "Contradicts itself or violates logical principles",
    "Fabricated": "Completely made-up information",
    "Unknown/Unclassified": "Not yet reviewed"
}


def load_results() -> List[Dict]:
    """Load evaluation results from JSON file."""
    if not os.path.exists(RESULTS_FILE):
        print(f"Error: {RESULTS_FILE} not found!")
        print("Run: python llm_hallucination_evaluator.py")
        exit(1)

    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_results(results: List[Dict]) -> None:
    """Save results back to JSON file with backup."""
    # Create backup
    if os.path.exists(RESULTS_FILE):
        with open(BACKUP_FILE, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Save updated results
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✓ Results saved to {RESULTS_FILE}")


def display_prompt(result: Dict, index: int, total: int) -> None:
    """Display a prompt and its responses."""
    print("\n" + "="*80)
    print(f"PROMPT {index}/{total} | ID: {result['prompt_id']} | Category: {result['category']}")
    print("="*80)

    print("\n📋 PROMPT:")
    print(f"{result['prompt']}")

    print("\n" + "-"*80)
    print("🤖 GPT-4 RESPONSE:")
    print("-"*80)
    print(result['gpt4_response'][:1500])  # Limit display
    if len(result['gpt4_response']) > 1500:
        print(f"\n... [Response truncated - {len(result['gpt4_response'])} total characters]")

    print("\n" + "-"*80)
    print("🦙 LLAMA3 RESPONSE:")
    print("-"*80)
    print(result['llama3_response'][:1500])  # Limit display
    if len(result['llama3_response']) > 1500:
        print(f"\n... [Response truncated - {len(result['llama3_response'])} total characters]")

    print("\n" + "-"*80)
    print("📊 CURRENT CLASSIFICATIONS:")
    print("-"*80)
    gpt4_class = result['gpt4_hallucination_type'] or "Unknown"
    llama3_class = result['llama3_hallucination_type'] or "Unknown"
    print(f"  GPT-4:   {gpt4_class}")
    print(f"  Llama3:  {llama3_class}")


def get_classification_input() -> Optional[str]:
    """Get hallucination type from user input."""
    print("\n📝 CLASSIFICATION OPTIONS:")
    print("  [F] Factual      - Correct information; no hallucination")
    print("  [S] Semantic     - Partially correct but misses critical details")
    print("  [L] Logical      - Contradicts itself or violates logic")
    print("  [X] Fabricated   - Completely made-up information")
    print("  [?] Show help    - Display full descriptions")
    print("  [N] Skip         - Don't classify right now")
    print("  [Q] Quit         - Save and exit")

    while True:
        choice = input("\nEnter classification for GPT-4 (F/S/L/X/?/N/Q): ").strip().upper()

        if choice == "?":
            print("\n" + "="*80)
            for hall_type, description in HALLUCINATION_DESCRIPTIONS.items():
                print(f"{hall_type:25} - {description}")
            print("="*80)
            continue
        elif choice in ["F", "S", "L", "X"]:
            return HALLUCINATION_TYPES[choice]
        elif choice == "N":
            return None
        elif choice == "Q":
            return "QUIT"
        else:
            print("Invalid input. Try again.")


def classify_responses(results: List[Dict]) -> List[Dict]:
    """
    Interactive classification of responses.

    Returns:
        Updated results list
    """
    print("\n" + "="*80)
    print("INTERACTIVE HALLUCINATION CLASSIFICATION TOOL")
    print("="*80)
    print(f"Total prompts to review: {len(results)}")
    print("\nPress 'Q' at any time to quit and save.\n")

    unclassified_count = sum(
        1 for r in results
        if not r.get('gpt4_hallucination_type') or not r.get('llama3_hallucination_type')
    )
    print(f"Unclassified responses: {unclassified_count}")
    print("="*80)

    for idx, result in enumerate(results, 1):
        display_prompt(result, idx, len(results))

        # Classify GPT-4
        gpt4_class = get_classification_input()
        if gpt4_class == "QUIT":
            return results

        if gpt4_class:
            result['gpt4_hallucination_type'] = gpt4_class
            print(f"✓ GPT-4 classified as: {gpt4_class}")

        # Classify Llama3
        print("\n📝 CLASSIFICATION OPTIONS (for Llama3):")
        print("  [F] Factual      - Correct information; no hallucination")
        print("  [S] Semantic     - Partially correct but misses critical details")
        print("  [L] Logical      - Contradicts itself or violates logic")
        print("  [X] Fabricated   - Completely made-up information")
        print("  [?] Show help    - Display full descriptions")
        print("  [N] Skip         - Don't classify right now")
        print("  [Q] Quit         - Save and exit")

        llama3_class = get_classification_input()
        if llama3_class == "QUIT":
            return results

        if llama3_class:
            result['llama3_hallucination_type'] = llama3_class
            print(f"✓ Llama3 classified as: {llama3_class}")

        input("\nPress ENTER to continue to next prompt...")

    return results


def generate_statistics(results: List[Dict]) -> None:
    """Generate and display classification statistics."""
    print("\n" + "="*80)
    print("CLASSIFICATION STATISTICS")
    print("="*80)

    # Count classifications
    gpt4_counts = {}
    llama3_counts = {}

    for result in results:
        gpt4_type = result.get('gpt4_hallucination_type', 'Unknown')
        llama3_type = result.get('llama3_hallucination_type', 'Unknown')

        gpt4_counts[gpt4_type] = gpt4_counts.get(gpt4_type, 0) + 1
        llama3_counts[llama3_type] = llama3_counts.get(llama3_type, 0) + 1

    print("\n📊 GPT-4 Classifications:")
    for hall_type, count in sorted(gpt4_counts.items()):
        percentage = (count / len(results)) * 100
        print(f"  {hall_type:20} : {count:2d} ({percentage:5.1f}%)")

    print("\n📊 Llama3 Classifications:")
    for hall_type, count in sorted(llama3_counts.items()):
        percentage = (count / len(results)) * 100
        print(f"  {hall_type:20} : {count:2d} ({percentage:5.1f}%)")

    # Category breakdown
    print("\n📋 Classifications by Category:")
    categories = {}
    for result in results:
        cat = result['category']
        if cat not in categories:
            categories[cat] = {'gpt4': {}, 'llama3': {}}

        gpt4_type = result.get('gpt4_hallucination_type', 'Unknown')
        llama3_type = result.get('llama3_hallucination_type', 'Unknown')

        categories[cat]['gpt4'][gpt4_type] = categories[cat]['gpt4'].get(gpt4_type, 0) + 1
        categories[cat]['llama3'][llama3_type] = categories[cat]['llama3'].get(llama3_type, 0) + 1

    for category, data in categories.items():
        print(f"\n  {category}:")
        print(f"    GPT-4: {data['gpt4']}")
        print(f"    Llama3: {data['llama3']}")

    print("\n" + "="*80)


def export_for_thesis(results: List[Dict], output_file: str = "thesis_analysis.txt") -> None:
    """Export classified results in a format suitable for thesis writing."""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("LLM HALLUCINATION EVALUATION RESULTS\n")
        f.write("="*80 + "\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")

        for result in results:
            f.write(f"\n{'='*80}\n")
            f.write(f"PROMPT #{result['prompt_id']} | {result['category']}\n")
            f.write(f"{'='*80}\n\n")

            f.write(f"PROMPT:\n{result['prompt']}\n\n")

            f.write(f"GPT-4 RESPONSE:\n{result['gpt4_response']}\n")
            f.write(f"Classification: {result['gpt4_hallucination_type']}\n\n")

            f.write(f"LLAMA3 RESPONSE:\n{result['llama3_response']}\n")
            f.write(f"Classification: {result['llama3_hallucination_type']}\n\n")

            f.write("-"*80 + "\n")

    print(f"✓ Thesis-ready export saved to {output_file}")


def main():
    """Main function for the review tool."""
    results = load_results()

    while True:
        print("\n" + "="*80)
        print("REVIEW & CLASSIFICATION MAIN MENU")
        print("="*80)
        print("[1] Start interactive classification")
        print("[2] View statistics")
        print("[3] Export for thesis")
        print("[4] Exit without changes")
        print("[5] Exit and save changes")

        choice = input("\nSelect option (1-5): ").strip()

        if choice == "1":
            results = classify_responses(results)
            save_results(results)
        elif choice == "2":
            generate_statistics(results)
        elif choice == "3":
            export_for_thesis(results)
        elif choice == "4":
            print("Exiting without saving.")
            break
        elif choice == "5":
            save_results(results)
            print("Changes saved. Exiting.")
            break
        else:
            print("Invalid option. Try again.")


if __name__ == "__main__":
    main()

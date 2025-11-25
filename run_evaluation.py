"""
RAG Evaluation Script for Legal RAG System
==========================================
Evaluates the Legal RAG system using predefined question-answer pairs
and generates comprehensive evaluation metrics.

Usage:
    python run_evaluation.py --api-key YOUR_OPENAI_KEY [--cohere-key YOUR_COHERE_KEY]
"""

import os
import json
import argparse
from datetime import datetime
from typing import List, Dict
import sys

# Import the RAG system
from legal_rag_system_deployment import LegalRAGSystem, Config

def load_evaluation_dataset(dataset_path: str = "evaluation_dataset.json") -> List[Dict]:
    """Load the evaluation dataset"""
    with open(dataset_path, 'r') as f:
        return json.load(f)

def run_evaluation(openai_key: str, cohere_key: str = None, max_questions: int = None):
    """Run full evaluation on the dataset"""
    
    print("="*80)
    print("LEGAL RAG SYSTEM - EVALUATION")
    print("="*80)
    
    # Initialize system
    config = Config()
    rag_system = LegalRAGSystem(
        config=config,
        openai_key=openai_key,
        cohere_key=cohere_key
    )
    
    # Setup system
    print("\nSetting up RAG system...")
    rag_system._setup_llama_index()
    
    # Load or create index
    if os.path.exists(config.VECTOR_DB_PATH):
        print("Loading existing index...")
        rag_system.index = rag_system._load_existing_index()
    else:
        print("No index found! Please build the index first.")
        print("Run: python legal_rag_system_deployment.py")
        print("Then use the UI to build the index.")
        sys.exit(1)
    
    # Create engines
    rag_system.create_query_engine()
    rag_system.setup_evaluators()
    
    # Load dataset
    print("\nLoading evaluation dataset...")
    dataset = load_evaluation_dataset()
    
    if max_questions:
        dataset = dataset[:max_questions]
    
    print(f"Evaluating {len(dataset)} questions...")
    
    # Run evaluations
    results = []
    faithfulness_scores = []
    relevancy_scores = []
    
    for i, item in enumerate(dataset, 1):
        print(f"\n[{i}/{len(dataset)}] Evaluating: {item['question'][:60]}...")
        
        try:
            # Query the system
            answer, sources, evaluation = rag_system.query(
                item['question'],
                evaluate=True
            )
            
            # Store results
            result = {
                'question': item['question'],
                'reference_answer': item['reference_answer'],
                'generated_answer': answer,
                'query_type': item['query_type'],
                'difficulty': item['difficulty'],
                'num_sources': len(sources),
                'evaluation': evaluation
            }
            
            # Extract scores
            if evaluation:
                if 'faithfulness' in evaluation and 'score' in evaluation['faithfulness']:
                    faithfulness_scores.append(evaluation['faithfulness']['score'])
                if 'relevancy' in evaluation and 'score' in evaluation['relevancy']:
                    relevancy_scores.append(evaluation['relevancy']['score'])
            
            results.append(result)
            
            print(f"  ✓ Faithfulness: {evaluation['faithfulness'].get('score', 'N/A')}")
            print(f"  ✓ Relevancy: {evaluation['relevancy'].get('score', 'N/A')}")
            
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            results.append({
                'question': item['question'],
                'error': str(e)
            })
    
    # Calculate aggregate metrics
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0
    avg_relevancy = sum(relevancy_scores) / len(relevancy_scores) if relevancy_scores else 0
    
    print(f"\nAggregate Metrics:")
    print(f"  Questions Evaluated: {len(dataset)}")
    print(f"  Successful Evaluations: {len(faithfulness_scores)}")
    print(f"  Average Faithfulness Score: {avg_faithfulness:.3f}")
    print(f"  Average Relevancy Score: {avg_relevancy:.3f}")
    
    # Breakdown by difficulty
    print(f"\nBreakdown by Difficulty:")
    for difficulty in ['easy', 'medium', 'hard']:
        diff_results = [r for r in results if r.get('difficulty') == difficulty and 'evaluation' in r]
        if diff_results:
            faith_scores = [r['evaluation']['faithfulness'].get('score', 0) for r in diff_results 
                          if 'faithfulness' in r['evaluation']]
            rel_scores = [r['evaluation']['relevancy'].get('score', 0) for r in diff_results 
                        if 'relevancy' in r['evaluation']]
            
            if faith_scores and rel_scores:
                print(f"  {difficulty.title()}: "
                      f"Faithfulness={sum(faith_scores)/len(faith_scores):.3f}, "
                      f"Relevancy={sum(rel_scores)/len(rel_scores):.3f} "
                      f"(n={len(diff_results)})")
    
    # Breakdown by query type
    print(f"\nBreakdown by Query Type:")
    for qtype in ['factual', 'definitional', 'conceptual']:
        type_results = [r for r in results if r.get('query_type') == qtype and 'evaluation' in r]
        if type_results:
            faith_scores = [r['evaluation']['faithfulness'].get('score', 0) for r in type_results 
                          if 'faithfulness' in r['evaluation']]
            rel_scores = [r['evaluation']['relevancy'].get('score', 0) for r in type_results 
                        if 'relevancy' in r['evaluation']]
            
            if faith_scores and rel_scores:
                print(f"  {qtype.title()}: "
                      f"Faithfulness={sum(faith_scores)/len(faith_scores):.3f}, "
                      f"Relevancy={sum(rel_scores)/len(rel_scores):.3f} "
                      f"(n={len(type_results)})")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"evaluation_results_{timestamp}.json"
    
    output_data = {
        'timestamp': timestamp,
        'dataset_size': len(dataset),
        'config': {
            'llm_model': config.LLM_MODEL,
            'embedding_model': config.EMBEDDING_MODEL,
            'chunk_size': config.CHUNK_SIZE,
            'similarity_top_k': config.SIMILARITY_TOP_K,
            'use_reranker': config.USE_RERANKER and cohere_key is not None
        },
        'aggregate_metrics': {
            'avg_faithfulness': avg_faithfulness,
            'avg_relevancy': avg_relevancy,
            'successful_evaluations': len(faithfulness_scores),
            'total_questions': len(dataset)
        },
        'detailed_results': results
    }
    
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ Detailed results saved to: {output_file}")
    
    # Generate markdown report
    generate_markdown_report(output_data, f"evaluation_report_{timestamp}.md")
    
    return output_data

def generate_markdown_report(data: Dict, output_file: str):
    """Generate a markdown evaluation report"""
    
    metrics = data['aggregate_metrics']
    config = data['config']
    
    report = f"""# RAG Evaluation Report

**Generated:** {data['timestamp']}

## Summary

This evaluation assesses the Legal RAG System's performance on {data['dataset_size']} legal questions across different difficulty levels and query types.

## Configuration

| Parameter | Value |
|-----------|-------|
| LLM Model | {config['llm_model']} |
| Embedding Model | {config['embedding_model']} |
| Chunk Size | {config['chunk_size']} tokens |
| Similarity Top-K | {config['similarity_top_k']} |
| Reranking Enabled | {'Yes' if config['use_reranker'] else 'No'} |

## Overall Results

| Metric | Score |
|--------|-------|
| **Average Faithfulness** | **{metrics['avg_faithfulness']:.3f}** |
| **Average Relevancy** | **{metrics['avg_relevancy']:.3f}** |
| Questions Evaluated | {metrics['total_questions']} |
| Successful Evaluations | {metrics['successful_evaluations']} |
| Success Rate | {(metrics['successful_evaluations']/metrics['total_questions']*100):.1f}% |

### Interpretation

- **Faithfulness Score**: Measures whether the answer is supported by the retrieved source documents
  - Score > 0.8: Excellent - answers well-grounded in sources
  - Score 0.6-0.8: Good - mostly supported by sources
  - Score < 0.6: Needs improvement
  
- **Relevancy Score**: Measures whether the answer addresses the question
  - Score > 0.8: Excellent - directly answers the question
  - Score 0.6-0.8: Good - relevant but may lack focus
  - Score < 0.6: Needs improvement

## Breakdown by Difficulty

"""
    
    # Add difficulty breakdown
    for difficulty in ['easy', 'medium', 'hard']:
        diff_results = [r for r in data['detailed_results'] 
                       if r.get('difficulty') == difficulty and 'evaluation' in r]
        if diff_results:
            faith_scores = [r['evaluation']['faithfulness'].get('score', 0) for r in diff_results 
                          if 'faithfulness' in r['evaluation']]
            rel_scores = [r['evaluation']['relevancy'].get('score', 0) for r in diff_results 
                        if 'relevancy' in r['evaluation']]
            
            if faith_scores and rel_scores:
                report += f"""### {difficulty.title()} Questions (n={len(diff_results)})

| Metric | Score |
|--------|-------|
| Faithfulness | {sum(faith_scores)/len(faith_scores):.3f} |
| Relevancy | {sum(rel_scores)/len(rel_scores):.3f} |

"""
    
    report += """## Breakdown by Query Type

"""
    
    # Add query type breakdown
    for qtype in ['factual', 'definitional', 'conceptual']:
        type_results = [r for r in data['detailed_results'] 
                       if r.get('query_type') == qtype and 'evaluation' in r]
        if type_results:
            faith_scores = [r['evaluation']['faithfulness'].get('score', 0) for r in type_results 
                          if 'faithfulness' in r['evaluation']]
            rel_scores = [r['evaluation']['relevancy'].get('score', 0) for r in type_results 
                        if 'relevancy' in r['evaluation']]
            
            if faith_scores and rel_scores:
                report += f"""### {qtype.title()} Questions (n={len(type_results)})

| Metric | Score |
|--------|-------|
| Faithfulness | {sum(faith_scores)/len(faith_scores):.3f} |
| Relevancy | {sum(rel_scores)/len(rel_scores):.3f} |

"""
    
    report += """## Sample Results

Below are some example questions and their evaluation scores:

"""
    
    # Add sample results (first 5)
    sample_results = [r for r in data['detailed_results'] if 'evaluation' in r][:5]
    for i, result in enumerate(sample_results, 1):
        faith = result['evaluation']['faithfulness'].get('score', 'N/A')
        rel = result['evaluation']['relevancy'].get('score', 'N/A')
        
        report += f"""### Example {i}

**Question:** {result['question']}

**Difficulty:** {result['difficulty'].title()} | **Type:** {result['query_type'].title()}

**Evaluation Scores:**
- Faithfulness: {faith}
- Relevancy: {rel}

**Generated Answer:**
{result['generated_answer'][:300]}...

---

"""
    
    report += """## Conclusions

"""
    
    # Add conclusions based on scores
    if metrics['avg_faithfulness'] >= 0.8 and metrics['avg_relevancy'] >= 0.8:
        report += """✅ **Excellent Performance**: The RAG system demonstrates strong faithfulness and relevancy across all question types. Answers are well-grounded in source documents and directly address user questions.

"""
    elif metrics['avg_faithfulness'] >= 0.6 and metrics['avg_relevancy'] >= 0.6:
        report += """✓ **Good Performance**: The RAG system shows good faithfulness and relevancy. Most answers are supported by sources and address questions appropriately, with room for optimization.

"""
    else:
        report += """⚠️ **Needs Improvement**: The RAG system would benefit from tuning. Consider adjusting chunk size, retrieval parameters, or enhancing the prompt template.

"""
    
    report += """### Recommendations

1. **Strengths**: The system performs well on {} questions
2. **Areas for Improvement**: Consider optimizing for {} questions
3. **Next Steps**: {}

## Methodology

This evaluation uses LlamaIndex's built-in evaluators:
- **FaithfulnessEvaluator**: Checks if the response is supported by source documents
- **RelevancyEvaluator**: Checks if the response addresses the query

Each question in the evaluation dataset includes:
- Question text
- Reference answer (for context)
- Query type (factual, definitional, conceptual)
- Difficulty level (easy, medium, hard)

The system retrieves relevant documents and generates answers without access to reference answers, ensuring unbiased evaluation.

---

**Evaluation completed successfully** ✅
""".format(
        "all" if metrics['avg_faithfulness'] >= 0.8 else "most",
        "complex/hard" if metrics['avg_faithfulness'] < 0.7 else "edge cases",
        "Monitor performance over time" if metrics['avg_faithfulness'] >= 0.8 else "Fine-tune retrieval parameters"
    )
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✓ Markdown report saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Evaluate Legal RAG System')
    parser.add_argument('--api-key', required=True, help='OpenAI API key')
    parser.add_argument('--cohere-key', help='Cohere API key (optional)')
    parser.add_argument('--max-questions', type=int, help='Maximum questions to evaluate (default: all)')
    
    args = parser.parse_args()
    
    run_evaluation(
        openai_key=args.api_key,
        cohere_key=args.cohere_key,
        max_questions=args.max_questions
    )

if __name__ == "__main__":
    main()

import time
import psutil
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder
import os

class MBAPerformanceAnalyzer:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        
    def measure_algorithm_performance(self, algorithm_func, basket_df, min_support, algorithm_name):
        """Measure time and space complexity"""
        print(f"\n Testing {algorithm_name} Algorithm...")
        
        # Memory before
        memory_before = self.process.memory_info().rss / 1024 / 1024  # MB
        
        # Time execution
        start_time = time.time()
        try:
            result = algorithm_func(basket_df, min_support=min_support, use_colnames=True)
            end_time = time.time()
            success = True
        except Exception as e:
            end_time = time.time()
            result = pd.DataFrame()
            success = False
            print(f" Error in {algorithm_name}: {str(e)}")
        
        # Memory after
        memory_after = self.process.memory_info().rss / 1024 / 1024  # MB
        
        execution_time = end_time - start_time
        memory_usage = memory_after - memory_before
        
        return {
            'algorithm': algorithm_name,
            'execution_time': execution_time,
            'memory_usage': memory_usage,
            'dataset_size': len(basket_df),
            'num_products': len(basket_df.columns),
            'frequent_itemsets': len(result) if success else 0,
            'success': success
        }
    
    def analyze_complexity(self, processed_data, min_support=0.01):
        """Compare algorithm complexity"""
        print("=" * 60)
        print(" ALGORITHM COMPLEXITY ANALYSIS")
        print("=" * 60)
        
        basket_df = processed_data.get('basket_df', pd.DataFrame())
        if basket_df.empty:
            print(" No basket data available for analysis")
            return
        
        print(f" Dataset Info:")
        print(f"   • Transactions: {len(basket_df):,}")
        print(f"   • Products: {len(basket_df.columns):,}")
        print(f"   • Sparsity: {(1 - basket_df.sum().sum() / (len(basket_df) * len(basket_df.columns))) * 100:.2f}%")
        print(f"   • Min Support: {min_support}")
        
        # Test Apriori
        apriori_results = self.measure_algorithm_performance(apriori, basket_df, min_support, "Apriori")
        
        # Test FP-Growth
        fpgrowth_results = self.measure_algorithm_performance(fpgrowth, basket_df, min_support, "FP-Growth")
        
        # Display results
        print(f"\n COMPLEXITY RESULTS:")
        print("-" * 50)
        
        for results in [apriori_results, fpgrowth_results]:
            if results['success']:
                print(f"\n{results['algorithm']} Algorithm:")
                print(f"    Execution Time: {results['execution_time']:.4f} seconds")
                print(f"    Memory Usage: {results['memory_usage']:.2f} MB")
                print(f"    Frequent Itemsets Found: {results['frequent_itemsets']:,}")
                
                # Performance classification
                if results['execution_time'] < 2:
                    time_grade = " Excellent"
                elif results['execution_time'] < 10:
                    time_grade = " Good"
                else:
                    time_grade = " Needs Optimization"
                
                if results['memory_usage'] < 50:
                    memory_grade = " Excellent"
                elif results['memory_usage'] < 200:
                    memory_grade = " Good"
                else:
                    memory_grade = " High Usage"
                
                print(f"    Time Performance: {time_grade}")
                print(f"    Memory Performance: {memory_grade}")
        
        return [apriori_results, fpgrowth_results]
    
    def evaluate_rule_accuracy(self, rules, processed_data):
        """Evaluate rule quality and accuracy"""
        print("\n" + "=" * 60)
        print(" RULE ACCURACY & QUALITY ANALYSIS")
        print("=" * 60)
        
        if rules.empty:
            print(" No association rules to analyze")
            return
        
        print(f" Rule Statistics:")
        print(f"   • Total Rules: {len(rules):,}")
        print(f"   • Average Support: {rules['support'].mean():.4f}")
        print(f"   • Average Confidence: {rules['confidence'].mean():.4f}")
        print(f"   • Average Lift: {rules['lift'].mean():.4f}")
        
        # Rule Quality Categories
        strong_rules = len(rules[(rules['confidence'] >= 0.7) & (rules['lift'] >= 1.5)])
        moderate_rules = len(rules[(rules['confidence'] >= 0.5) & (rules['lift'] >= 1.2)])
        weak_rules = len(rules[(rules['confidence'] < 0.5) | (rules['lift'] < 1.2)])
        
        print(f"\n Rule Quality Distribution:")
        print(f"    Strong Rules (Conf ≥ 70%, Lift ≥ 1.5): {strong_rules:,} ({strong_rules/len(rules)*100:.1f}%)")
        print(f"    Moderate Rules (Conf ≥ 50%, Lift ≥ 1.2): {moderate_rules:,} ({moderate_rules/len(rules)*100:.1f}%)")
        print(f"    Weak Rules: {weak_rules:,} ({weak_rules/len(rules)*100:.1f}%)")
        
        # Business Relevance
        actionable_rules = len(rules[(rules['confidence'] >= 0.6) & (rules['lift'] >= 1.3)])
        high_support_rules = len(rules[rules['support'] >= 0.01])
        
        print(f"\n Business Relevance:")
        print(f"    Actionable Rules: {actionable_rules:,} ({actionable_rules/len(rules)*100:.1f}%)")
        print(f"    High Support Rules: {high_support_rules:,} ({high_support_rules/len(rules)*100:.1f}%)")
        
        # Statistical Analysis
        print(f"\n Statistical Measures:")
        print(f"   • Support Range: {rules['support'].min():.4f} - {rules['support'].max():.4f}")
        print(f"   • Confidence Range: {rules['confidence'].min():.4f} - {rules['confidence'].max():.4f}")
        print(f"   • Lift Range: {rules['lift'].min():.4f} - {rules['lift'].max():.4f}")
        print(f"   • Support Std Dev: {rules['support'].std():.4f}")
        print(f"   • Confidence Std Dev: {rules['confidence'].std():.4f}")
        print(f"   • Lift Std Dev: {rules['lift'].std():.4f}")
        
        # Cross-validation
        self.cross_validate_rules(processed_data, rules)
    
    def cross_validate_rules(self, processed_data, rules, test_split=0.3):
        """Cross-validate rules on held-out data"""
        print(f"\n Cross-Validation Analysis (Test Split: {test_split*100:.0f}%):")
        print("-" * 40)
        
        transactions = processed_data.get('transactions', [])
        if not transactions:
            print(" No transaction data for cross-validation")
            return
        
        split_idx = int(len(transactions) * (1 - test_split))
        test_transactions = transactions[split_idx:]
        
        validation_results = []
        
        for _, rule in rules.head(100).iterrows():  # Test top 100 rules for speed
            antecedents = set(rule['antecedents'])
            consequents = set(rule['consequents'])
            
            antecedent_count = 0
            rule_count = 0
            
            for transaction in test_transactions:
                transaction_set = set(transaction)
                if antecedents.issubset(transaction_set):
                    antecedent_count += 1
                    if consequents.issubset(transaction_set):
                        rule_count += 1
            
            test_support = rule_count / len(test_transactions) if len(test_transactions) > 0 else 0
            test_confidence = rule_count / antecedent_count if antecedent_count > 0 else 0
            
            support_accuracy = 1 - abs(rule['support'] - test_support)
            confidence_accuracy = 1 - abs(rule['confidence'] - test_confidence)
            
            validation_results.append({
                'support_accuracy': support_accuracy,
                'confidence_accuracy': confidence_accuracy
            })
        
        if validation_results:
            validation_df = pd.DataFrame(validation_results)
            avg_support_acc = validation_df['support_accuracy'].mean()
            avg_confidence_acc = validation_df['confidence_accuracy'].mean()
            
            print(f"    Average Support Accuracy: {avg_support_acc:.2%}")
            print(f"    Average Confidence Accuracy: {avg_confidence_acc:.2%}")
            
            if avg_support_acc > 0.8 and avg_confidence_acc > 0.8:
                print("    Validation Result: EXCELLENT - High accuracy on unseen data")
            elif avg_support_acc > 0.6 and avg_confidence_acc > 0.6:
                print("    Validation Result: GOOD - Acceptable accuracy")
            else:
                print("    Validation Result: POOR - Low accuracy, may be overfitting")

def run_performance_analysis():
    """Main function to run complete performance analysis"""
    print(" MARKET BASKET ANALYSIS - PERFORMANCE ANALYZER")
    print("=" * 60)
    
    analyzer = MBAPerformanceAnalyzer()
    
    # You need to load your processed data here
    # Replace this with your actual data loading
    try:
        # Example: Load your processed data
        # processed_data = load_your_processed_data()
        # rules = load_your_rules()
        
        print("  Please integrate this script with your actual data:")
        print("   1. Load your processed_data from session_state")
        print("   2. Load your analysis_results/rules from session_state")
        print("   3. Update the data loading section below")
        
        # INTEGRATE YOUR DATA HERE:
        # processed_data = st.session_state.processed_data
        # rules = st.session_state.analysis_results['rules']
        
        # For demo purposes - remove this when integrating
        return
        
        # Run complexity analysis
        complexity_results = analyzer.analyze_complexity(processed_data)
        
        # Run accuracy analysis
        analyzer.evaluate_rule_accuracy(rules, processed_data)
        
        print("\n" + "=" * 60)
        print(" PERFORMANCE ANALYSIS COMPLETE")
        print("=" * 60)
        
    except Exception as e:
        print(f" Error during analysis: {str(e)}")
        print("Please ensure your data is properly loaded and processed.")

if __name__ == "__main__":
    run_performance_analysis()

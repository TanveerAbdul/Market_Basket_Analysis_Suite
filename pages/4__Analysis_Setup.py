import streamlit as st
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from utils.styles import load_custom_css
import pandas as pd
import time
import psutil
import os
import numpy as np

st.set_page_config(page_title="Analysis Setup", page_icon="", layout="wide")
load_custom_css()

# Check prerequisites
if 'processed_data' not in st.session_state:
    st.error(" No processed data found. Please complete data processing first.")
    if st.button(" Go to Data Processing"):
        st.switch_page("pages/3__Data_Processing.py")
    st.stop()

processed = st.session_state.processed_data

# Performance Analyzer Class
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
            return None, None
        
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
        
        return apriori_results, fpgrowth_results
    
    def evaluate_rule_accuracy(self, rules, processed_data):
        """Evaluate rule quality and accuracy"""
        print("\n" + "=" * 60)
        print(" RULE ACCURACY & QUALITY ANALYSIS")
        print("=" * 60)
        
        if rules.empty:
            print(" No association rules to analyze")
            return None
        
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
        
        # Cross-validation
        accuracy_score = self.cross_validate_rules(processed_data, rules)
        
        return {
            'total_rules': len(rules),
            'avg_support': rules['support'].mean(),
            'avg_confidence': rules['confidence'].mean(),
            'avg_lift': rules['lift'].mean(),
            'strong_rules': strong_rules,
            'moderate_rules': moderate_rules,
            'weak_rules': weak_rules,
            'actionable_rules': actionable_rules,
            'accuracy_score': accuracy_score
        }
    
    def cross_validate_rules(self, processed_data, rules, test_split=0.3):
        """Cross-validate rules on held-out data"""
        print(f"\n Cross-Validation Analysis (Test Split: {test_split*100:.0f}%):")
        print("-" * 40)
        
        transactions = processed_data.get('transactions', [])
        if not transactions:
            print(" No transaction data for cross-validation")
            return 0
        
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
            overall_accuracy = (avg_support_acc + avg_confidence_acc) / 2
            
            print(f"    Average Support Accuracy: {avg_support_acc:.2%}")
            print(f"    Average Confidence Accuracy: {avg_confidence_acc:.2%}")
            print(f"    Overall Accuracy: {overall_accuracy:.2%}")
            
            if overall_accuracy > 0.8:
                print("    Validation Result: EXCELLENT - High accuracy on unseen data")
            elif overall_accuracy > 0.6:
                print("    Validation Result: GOOD - Acceptable accuracy")
            else:
                print("    Validation Result: POOR - Low accuracy, may be overfitting")
            
            return overall_accuracy
        
        return 0

# Initialize performance analyzer
if 'performance_analyzer' not in st.session_state:
    st.session_state.performance_analyzer = MBAPerformanceAnalyzer()

# Page header
st.markdown("""
<div class="page-header-enhanced">
    <h1> Analysis Setup</h1>
    <p>Configure algorithm parameters and run market basket analysis</p>
</div>
""", unsafe_allow_html=True)

# Algorithm selection and parameter configuration
st.markdown('<div class="card-container-enhanced">', unsafe_allow_html=True)
st.subheader(" Algorithm Configuration")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Algorithm Selection")
    algorithm = st.selectbox(
        "Choose Algorithm:",
        ["Apriori", "FP-Growth"],
        help="Apriori: Classic algorithm, works well with smaller datasets\nFP-Growth: Faster for larger datasets"
    )
    
    st.markdown("### Support Configuration")
    # Smart support suggestion based on dataset size
    total_transactions = len(processed['transactions'])
    suggested_support = max(0.001, min(0.05, 20 / total_transactions))
    
    min_support = st.slider(
        "Minimum Support:",
        min_value=0.001,
        max_value=0.1,
        value=suggested_support,
        step=0.001,
        format="%.3f",
        help=f"Suggested: {suggested_support:.3f} based on {total_transactions:,} transactions"
    )
    
    st.info(f"This will find itemsets that appear in at least {int(min_support * total_transactions)} transactions")

with col2:
    st.markdown("### Rule Thresholds")
    
    min_confidence = st.slider(
        "Minimum Confidence:",
        min_value=0.1,
        max_value=1.0,
        value=0.3,
        step=0.05,
        format="%.2f",
        help="Probability that consequent is bought when antecedent is bought"
    )
    
    min_lift = st.slider(
        "Minimum Lift:",
        min_value=1.0,
        max_value=5.0,
        value=1.2,
        step=0.1,
        format="%.1f",
        help="How much more likely the consequent is bought when antecedent is bought"
    )
    
    st.markdown("### Advanced Options")
    max_len = st.slider(
        "Maximum Itemset Length:",
        min_value=2,
        max_value=8,
        value=4,
        help="Maximum number of items in an itemset"
    )

st.markdown('</div>', unsafe_allow_html=True)

# Parameter explanation
st.markdown('<div class="card-container-enhanced">', unsafe_allow_html=True)
st.subheader(" Parameter Guide")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    ** Support**
    - Measures how frequently an itemset appears
    - Higher values = more common patterns
    - Lower values = discover rare patterns
    - Range: 0.001 (0.1%) to 0.1 (10%)
    """)

with col2:
    st.markdown("""
    ** Confidence**
    - Measures rule reliability
    - Higher values = stronger rules
    - 0.5 = 50% chance consequent bought
    - Range: 0.1 (10%) to 1.0 (100%)
    """)

with col3:
    st.markdown("""
    ** Lift**
    - Measures association strength
    - 1.0 = no association
    - >1.0 = positive association
    - <1.0 = negative association
    """)

st.markdown('</div>', unsafe_allow_html=True)

# Run analysis
st.markdown('<div class="card-container-enhanced">', unsafe_allow_html=True)
st.subheader(" Execute Analysis")

# Estimated runtime
estimated_time = "< 1 minute" if total_transactions < 1000 else "1-3 minutes" if total_transactions < 10000 else "3-10 minutes"
st.info(f" **Dataset Info**: {total_transactions:,} transactions, {len(processed['basket_df'].columns):,} products  \n **Estimated Runtime**: {estimated_time}")

# Analysis execution
if st.button(" Execute Market Basket Analysis", type="primary", use_container_width=True):
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Find frequent itemsets
        status_text.text(f"Step 1/4: Running {algorithm} algorithm...")
        progress_bar.progress(25)
        
        if algorithm == "Apriori":
            frequent_itemsets = apriori(
                processed['basket_df'], 
                min_support=min_support, 
                use_colnames=True,
                max_len=max_len
            )
        else:  # FP-Growth
            frequent_itemsets = fpgrowth(
                processed['basket_df'], 
                min_support=min_support, 
                use_colnames=True,
                max_len=max_len
            )
        
        if len(frequent_itemsets) == 0:
            progress_bar.empty()
            status_text.empty()
            st.warning(" No frequent itemsets found. Try lowering the support threshold.")
            st.stop()
        
        # Step 2: Generate association rules
        status_text.text("Step 2/4: Generating association rules...")
        progress_bar.progress(50)
        
        rules = association_rules(
            frequent_itemsets, 
            metric="confidence", 
            min_threshold=min_confidence
        )
        
        # Filter by lift
        rules = rules[rules['lift'] >= min_lift]
        
        if len(rules) == 0:
            st.warning(" No association rules found with current thresholds.")
            rules_found = False
        else:
            rules_found = True
            
            # Sort by confidence and lift
            rules = rules.sort_values(['confidence', 'lift'], ascending=False)
            
            # Add string representations for display
            rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
            rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))
        
        # Step 3: Store results
        status_text.text("Step 3/4: Preparing results...")
        progress_bar.progress(75)
        
        st.session_state.analysis_results = {
            'frequent_itemsets': frequent_itemsets,
            'rules': rules if rules_found else pd.DataFrame(),
            'algorithm': algorithm,
            'parameters': {
                'min_support': min_support,
                'min_confidence': min_confidence,
                'min_lift': min_lift,
                'max_len': max_len
            }
        }
        
        st.session_state.current_step = 5
        st.session_state.analysis_complete = True
        st.session_state.export_ready = True
        
        # Step 4: Run Performance Analysis
        status_text.text("Step 4/4: Running performance analysis...")
        progress_bar.progress(100)
        
        # Print performance analysis to command prompt
        print("\n" + " MARKET BASKET ANALYSIS - PERFORMANCE REPORT" + "\n" + "=" * 60)
        
        analyzer = st.session_state.performance_analyzer
        
        # Run complexity analysis
        apriori_perf, fpgrowth_perf = analyzer.analyze_complexity(processed, min_support)
        
        # Run accuracy analysis if rules found
        accuracy_results = None
        if rules_found:
            accuracy_results = analyzer.evaluate_rule_accuracy(rules, processed)
        
        print("\n" + "=" * 60)
        print(" PERFORMANCE ANALYSIS COMPLETE")
        print("=" * 60)
        
        # Store performance results
        st.session_state.performance_results = {
            'apriori_performance': apriori_perf,
            'fpgrowth_performance': fpgrowth_perf,
            'accuracy_results': accuracy_results
        }
        
        progress_bar.empty()
        status_text.empty()
        
        # Success message
        if rules_found:
            st.markdown(f"""
            <div class="success-box-enhanced">
                <strong> Analysis completed successfully!</strong><br>
                Found {len(frequent_itemsets)} frequent itemsets and {len(rules)} association rules using {algorithm}.<br>
                <strong> Performance analysis available below!</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="warning-box-enhanced">
                <strong> Partial success!</strong><br>
                Found {len(frequent_itemsets)} frequent itemsets but no association rules with current thresholds.<br>
                <strong> Complexity analysis available below!</strong>
            </div>
            """, unsafe_allow_html=True)
        
        # Quick results preview
        st.subheader(" Quick Results Preview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card-enhanced">
                <div class="metric-icon"></div>
                <div class="metric-value">{len(frequent_itemsets)}</div>
                <div class="metric-label">Frequent Itemsets</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            rules_count = len(rules) if rules_found else 0
            st.markdown(f"""
            <div class="metric-card-enhanced">
                <div class="metric-icon"></div>
                <div class="metric-value">{rules_count}</div>
                <div class="metric-label">Association Rules</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            max_support = frequent_itemsets['support'].max()
            st.markdown(f"""
            <div class="metric-card-enhanced">
                <div class="metric-icon"></div>
                <div class="metric-value">{max_support:.3f}</div>
                <div class="metric-label">Max Support</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            max_lift = rules['lift'].max() if rules_found else 0
            st.markdown(f"""
            <div class="metric-card-enhanced">
                <div class="metric-icon"></div>
                <div class="metric-value">{max_lift:.2f}</div>
                <div class="metric-label">Max Lift</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show top results
        if len(frequent_itemsets) > 0:
            st.subheader(" Top Frequent Itemsets")
            display_itemsets = frequent_itemsets.head(5).copy()
            display_itemsets['itemsets'] = display_itemsets['itemsets'].apply(lambda x: ', '.join(list(x)))
            st.dataframe(
                display_itemsets[['itemsets', 'support']].rename(columns={
                    'itemsets': 'Items',
                    'support': 'Support'
                }), 
                use_container_width=True
            )
        
        if rules_found and len(rules) > 0:
            st.subheader(" Top Association Rules")
            display_rules = rules.head(5)[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']].copy()
            display_rules.columns = ['Antecedents (If)', 'Consequents (Then)', 'Support', 'Confidence', 'Lift']
            display_rules = display_rules.round(4)
            st.dataframe(display_rules, use_container_width=True)
        
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.markdown(f"""
        <div class="error-box-enhanced">
            <strong> Analysis error:</strong><br>
            {str(e)}
            <br><br>
            <strong>Troubleshooting tips:</strong><br>
            • Try lowering the minimum support threshold<br>
            • Ensure your dataset has sufficient transactions<br>
            • Check that products appear in multiple transactions
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# SIMPLE PERFORMANCE ANALYSIS SECTION
if 'performance_results' in st.session_state and st.session_state.performance_results:
    st.markdown('<div class="card-container-enhanced">', unsafe_allow_html=True)
    st.subheader(" Performance Analysis")
    
    perf_results = st.session_state.performance_results
    
    # Complexity Analysis
    st.markdown("### Algorithm Complexity")
    
    col1, col2 = st.columns(2)
    
    # Apriori Performance
    if perf_results['apriori_performance'] and perf_results['apriori_performance']['success']:
        apriori_perf = perf_results['apriori_performance']
        
        with col1:
            st.markdown("#### Apriori Algorithm")
            st.metric("Execution Time", f"{apriori_perf['execution_time']:.3f} seconds")
            st.metric("Memory Usage", f"{apriori_perf['memory_usage']:.2f} MB")
            
            # Performance grade
            if apriori_perf['execution_time'] < 2:
                st.success(" Excellent Performance")
            elif apriori_perf['execution_time'] < 10:
                st.info(" Good Performance")
            else:
                st.warning(" Needs Optimization")
    
    # FP-Growth Performance
    if perf_results['fpgrowth_performance'] and perf_results['fpgrowth_performance']['success']:
        fpgrowth_perf = perf_results['fpgrowth_performance']
        
        with col2:
            st.markdown("#### FP-Growth Algorithm")
            st.metric("Execution Time", f"{fpgrowth_perf['execution_time']:.3f} seconds")
            st.metric("Memory Usage", f"{fpgrowth_perf['memory_usage']:.2f} MB")
            
            # Performance grade
            if fpgrowth_perf['execution_time'] < 2:
                st.success(" Excellent Performance")
            elif fpgrowth_perf['execution_time'] < 10:
                st.info(" Good Performance")
            else:
                st.warning(" Needs Optimization")
    
    # Accuracy Analysis
    if perf_results['accuracy_results']:
        st.markdown("### Rule Accuracy")
        
        accuracy = perf_results['accuracy_results']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Rules", f"{accuracy['total_rules']:,}")
            st.metric("Strong Rules", f"{accuracy['strong_rules']:,}")
            
        with col2:
            st.metric("Average Confidence", f"{accuracy['avg_confidence']:.3f}")
            st.metric("Average Lift", f"{accuracy['avg_lift']:.2f}")
            
        with col3:
            st.metric("Actionable Rules", f"{accuracy['actionable_rules']:,}")
            if accuracy['accuracy_score']:
                st.metric("Accuracy Score", f"{accuracy['accuracy_score']:.1%}")
        
        # Overall accuracy assessment
        if accuracy['accuracy_score']:
            if accuracy['accuracy_score'] > 0.8:
                st.success(" Excellent Accuracy - Rules are highly reliable")
            elif accuracy['accuracy_score'] > 0.6:
                st.info(" Good Accuracy - Rules are reasonably reliable")
            else:
                st.warning(" Poor Accuracy - Consider adjusting parameters")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Manual Performance Analysis Button
if 'analysis_results' in st.session_state and st.session_state.analysis_results:
    if not ('performance_results' in st.session_state and st.session_state.performance_results):
        st.markdown('<div class="card-container-enhanced">', unsafe_allow_html=True)
        st.subheader(" Performance Analysis")
        
        if st.button(" Run Performance Analysis", use_container_width=True):
            with st.spinner("Running performance analysis..."):
                print("\n" + " MANUAL PERFORMANCE ANALYSIS TRIGGERED" + "\n" + "=" * 60)
                
                analyzer = st.session_state.performance_analyzer
                rules = st.session_state.analysis_results.get('rules', pd.DataFrame())
                min_support = st.session_state.analysis_results['parameters']['min_support']
                
                # Run complexity analysis
                apriori_perf, fpgrowth_perf = analyzer.analyze_complexity(processed, min_support)
                
                # Run accuracy analysis
                accuracy_results = None
                if not rules.empty:
                    accuracy_results = analyzer.evaluate_rule_accuracy(rules, processed)
                
                print("\n" + "=" * 60)
                print(" MANUAL PERFORMANCE ANALYSIS COMPLETE")
                print("=" * 60)
                
                # Store results
                st.session_state.performance_results = {
                    'apriori_performance': apriori_perf,
                    'fpgrowth_performance': fpgrowth_perf,
                    'accuracy_results': accuracy_results
                }
                
            st.success(" Performance analysis completed! Results displayed above.")
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)

# Navigation buttons
if 'analysis_results' in st.session_state:
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button(" Back to Processing", use_container_width=True):
            st.switch_page("pages/3__Data_Processing.py")
    
    with col3:
        if st.button(" View Results", type="primary", use_container_width=True):
            st.switch_page("pages/5__Results_Dashboard.py")

# Sidebar info
st.sidebar.markdown("### Analysis Setup")
st.sidebar.info("""
**Current Step:** Configure & Execute Analysis

**Algorithm Options:**
- **Apriori**: Classic, reliable
- **FP-Growth**: Fast, efficient

**Key Parameters:**
- **Support**: Item frequency
- **Confidence**: Rule strength  
- **Lift**: Association power

**Performance Analysis:**
- Shows complexity metrics
- Displays accuracy scores
- Simple & easy to understand

**Tips:**
- Start with suggested values
- Lower support for rare patterns
- Higher confidence for reliable rules
""")

if 'analysis_results' in st.session_state:
    params = st.session_state.analysis_results.get('parameters', {})
    algorithm = st.session_state.analysis_results.get('algorithm', 'Unknown')
    
    if params and algorithm != 'Unknown':
        st.sidebar.markdown("### Current Settings")
        st.sidebar.write(f"**Algorithm:** {algorithm}")
        
        min_support = params.get('min_support')
        min_confidence = params.get('min_confidence')
        min_lift = params.get('min_lift')
        
        st.sidebar.write(f"**Min Support:** {min_support:.3f}" if min_support is not None else "**Min Support:** N/A")
        st.sidebar.write(f"**Min Confidence:** {min_confidence:.2f}" if min_confidence is not None else "**Min Confidence:** N/A")
        st.sidebar.write(f"**Min Lift:** {min_lift:.1f}" if min_lift is not None else "**Min Lift:** N/A")
    else:
        st.sidebar.info(" Complete analysis to see current settings")
else:
    st.sidebar.warning(" No analysis results available")

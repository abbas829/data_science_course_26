"""
assemble.py
Build and execution harness for Week 9 Day 58 Jupyter Notebook:
Week_9_Day_58_Advanced_Feature_Engineering_and_Feature_Representation.ipynb

Executes all code cells in sequence with persistent state, captures stdout,
display tables, and matplotlib figures (each figure standalone, no subplots, default styles),
validates nbformat schema, and writes to both workspace root and week_09/ directory.
"""

import os
import sys
import time
import io
import base64
import contextlib
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell, new_output

# Add build directory to path
BUILD_DIR = os.path.dirname(os.path.abspath(__file__))
if BUILD_DIR not in sys.path:
    sys.path.insert(0, BUILD_DIR)

import part01_foundations_roadmap_helpers as p01
import part02_representation_big_picture as p02
import part03_synthetic_dataset_and_split as p03
import part04_advanced_numerical_transforms as p04
import part05_high_cardinality_categoricals as p05
import part06_interactions_and_domain_features as p06
import part07_temporal_and_entity_representations as p07
import part08_text_representations_and_sparse as p08
import part09_dim_reduction_and_feature_selection as p09
import part10_custom_transformers_and_pipelines as p10
import part11_representation_comparison_and_drift as p11
import part12_debugging_lab_20_scenarios as p12
import part13_practice_exercises_50 as p13
import part14_challenges_and_master_project as p14
import part15_interview_mistakes_cheatsheets as p15

def main():
    print("=" * 80)
    print("ASSEMBLING & EXECUTING WEEK 9 DAY 58 NOTEBOOK")
    print("Advanced Feature Engineering, Feature Transformation, and Feature Representation")
    print("=" * 80)
    
    total_start = time.time()
    
    # 1. Collect all cells across 15 modular parts
    modules = [
        p01, p02, p03, p04, p05, p06, p07, p08, p09, p10,
        p11, p12, p13, p14, p15
    ]
    raw_cells = []
    
    for idx, mod in enumerate(modules, 1):
        mod_cells = mod.get_cells()
        print(f"Loaded Module {idx:02d} ({mod.__name__}): {len(mod_cells)} cells")
        raw_cells.extend(mod_cells)
        
    print(f"\nTotal collected cells: {len(raw_cells)}")
    
    # 2. Setup execution environment
    exec_globals = sys.modules['__main__'].__dict__
    captured_displays = []
    captured_figures = []
    
    def custom_display(*args):
        for arg in args:
            if hasattr(arg, '_repr_html_'):
                html = arg._repr_html_()
                text = str(arg)
                captured_displays.append({'text/html': html, 'text/plain': text})
            else:
                captured_displays.append({'text/plain': str(arg)})
                
    exec_globals['display'] = custom_display
    exec_globals['__name__'] = '__main__'
    
    # Hook matplotlib show for headless execution
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    def custom_show(*args, **kwargs):
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
            buf.seek(0)
            img_b64 = base64.b64encode(buf.read()).decode('utf-8')
            captured_figures.append(img_b64)
            plt.close(fig)
            
    exec_globals['plt_show_orig'] = plt.show
    plt.show = custom_show
    exec_globals['plt'] = plt
    
    # 3. Create notebook structure and execute code cells
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.13.0"
        }
    }
    
    execution_count = 1
    code_cell_index = 0
    
    for cell_idx, (cell_type, content) in enumerate(raw_cells, 1):
        if cell_type == "markdown":
            nb.cells.append(new_markdown_cell(content))
        elif cell_type == "code":
            code_cell_index += 1
            print(f"--> Executing Code Cell {code_cell_index} (Overall cell {cell_idx}/{len(raw_cells)})...", end="", flush=True)
            cell_start = time.time()
            
            # Reset capture buffers
            captured_displays.clear()
            captured_figures.clear()
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            
            cell_outputs = []
            
            try:
                import builtins
                for k, v in exec_globals.items():
                    if isinstance(v, type):
                        setattr(builtins, k, v)
                        setattr(sys.modules['__main__'], k, v)

                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    exec(content, exec_globals)

                for k, v in exec_globals.items():
                    if isinstance(v, type):
                        setattr(builtins, k, v)
                        setattr(sys.modules['__main__'], k, v)
                    
                # Capture any un-closed figures
                for fig_num in plt.get_fignums():
                    fig = plt.figure(fig_num)
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
                    buf.seek(0)
                    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
                    captured_figures.append(img_b64)
                    plt.close(fig)
                    
            except Exception as e:
                print(f" FAILED!")
                print("=" * 80)
                print(f"ERROR EXECUTING CODE CELL {code_cell_index}:")
                print("=" * 80)
                print("Code Content:\n", content)
                print("=" * 80)
                import traceback
                traceback.print_exc()
                sys.exit(1)
                
            stdout_str = stdout_buf.getvalue()
            stderr_str = stderr_buf.getvalue()
            
            # Attach stdout
            if stdout_str:
                cell_outputs.append(new_output(output_type='stream', name='stdout', text=stdout_str))
            if stderr_str:
                cell_outputs.append(new_output(output_type='stream', name='stderr', text=stderr_str))
                
            # Attach displays (DataFrames / tables)
            for disp in captured_displays:
                cell_outputs.append(new_output(output_type='display_data', data=disp))
                
            # Attach figures (base64 PNG)
            for fig_b64 in captured_figures:
                cell_outputs.append(new_output(
                    output_type='display_data',
                    data={'image/png': fig_b64, 'text/plain': '<Figure size at 0x...>'}
                ))
                
            code_cell = new_code_cell(content, execution_count=execution_count, outputs=cell_outputs)
            nb.cells.append(code_cell)
            execution_count += 1
            
            print(f" Done ({time.time() - cell_start:.2f}s)")
            
    total_elapsed = time.time() - total_start
    print(f"\nAll {code_cell_index} code cells executed successfully in {total_elapsed:.1f} seconds!")
    
    # 4. Validate notebook format
    print("\nValidating notebook schema against nbformat specifications...")
    nbformat.validate(nb)
    print("Notebook schema validation PASSED!")
    
    # 5. Save to designated output targets
    target_filename = "Week_9_Day_58_Advanced_Feature_Engineering_and_Feature_Representation.ipynb"
    workspace_root = os.path.abspath(os.path.join(BUILD_DIR, ".."))
    week09_dir = os.path.join(workspace_root, "week_09")
    os.makedirs(week09_dir, exist_ok=True)
    
    path_root = os.path.join(workspace_root, target_filename)
    path_week09 = os.path.join(week09_dir, target_filename)
    
    print(f"\nWriting notebook to workspace root: {path_root}")
    with open(path_root, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
        
    print(f"Writing notebook to week_09 folder:  {path_week09}")
    with open(path_week09, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
        
    size_mb = os.path.getsize(path_root) / (1024 * 1024)
    print(f"\nOutput file size: {size_mb:.2f} MB")
    print(f"Total cells: {len(nb.cells)} ({code_cell_index} code, {len(nb.cells) - code_cell_index} markdown)")
    print("=" * 80)
    print("NOTEBOOK BUILD & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()

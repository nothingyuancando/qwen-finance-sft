"""Author separate train/development/acceptance tasks; no regression manifest is imported."""

# Helpers are called immediately in the same loop iteration and never escape.
# ruff: noqa: B023
import argparse
import hashlib
import json
from pathlib import Path


def tasks(split, count):
    result = []
    for i in range(count):
        family = i % (10 if split == 'acceptance' else 6)
        n = {'train': 1000, 'valid': 2000, 'acceptance': 9000}[split] + i
        name, header = f'Statement{n}', f'StatementHeading{n}'
        selector = f'.statement-{n}'
        old, title, subtitle = f'待核对报告{n}', f'现金流核对{n}', f'冻结口径第{n}批'
        # Different document structures per split; not just renamed training files.
        middle = {'train': f'<section><p>经营现金流：{n}.25</p></section>',
                  'valid': f'<article aria-label="报表"><dl><dt>经营现金流</dt><dd>{n}.25</dd></dl></article>',
                  'acceptance': [f'<section><table><tbody><tr><th>现金流</th><td>{n}.25</td></tr></tbody></table></section>',
                                 f'<aside aria-label="冻结指标"><ul><li>现金流 {n}.25</li></ul></aside>',
                                 f'<article><details open><summary>冻结报表</summary><p>{n}.25</p></details></article>',
                                 f'<section><figure><figcaption>现金流</figcaption><output>{n}.25</output></figure></section>',
                                 f'<article><h2>冻结样本</h2><div role="group"><span>{n}.25</span></div></article>'][i // 10 % 5]}[split]
        heading = f'<header><h1>{old}</h1><p>保留原说明</p></header>'
        async_kw = '' if split == 'train' and i // 6 % 2 else 'async '
        if family == 8:
            async_kw = 'async '
        function = f'export default {async_kw}function {name}() {{ return <main className="statement-{n}">{heading}{middle}<footer>冻结合成样本，非真实行情</footer></main>; }}\n'
        extra = {'train': 'padding: 12px;', 'valid': 'padding: 16px; min-width: 0;',
                 'acceptance': 'padding: 20px; border: 1px solid #ddd;'}[split]
        css = f'{selector} {{ display: grid; gap: 8px; {extra} }}\n.audit-note {{ color: #555; }}\n'
        gap = {'train': 12, 'valid': 22, 'acceptance': 30}[split] + i % 4 * 2
        files = {'app/page.tsx': function, 'app/globals.css': css}
        expected = dict(files)
        plan, reads, user, readonly = [], [], '', False

        def edit_page(replacement, symbol=name):
            expected['app/page.tsx'] = replacement
            plan.append({'path': 'app/page.tsx', 'kind': 'typescript_symbol', 'symbol': symbol,
                         'replacement': replacement.strip()})

        def edit_css():
            rule = css.splitlines()[0].replace('gap: 8px', f'gap: {gap}px')
            expected['app/globals.css'] = css.replace(css.splitlines()[0], rule)
            plan.append({'path': 'app/globals.css', 'kind': 'css_rule', 'selector': selector,
                         'replacement': rule})

        if family == 0:
            edit_page(function.replace(old, title))
            user = f'请将 app/page.tsx 的主标题改成“{title}”，保留函数声明形式、财务数值和其他内容。'
        elif family == 1:
            edit_css()
            user = f'仅将 app/globals.css 中 {selector} 原规则的 gap 改为{gap}px，不追加覆盖规则，不改其他属性或页面。'
        elif family == 2:
            edit_page(function.replace(old, title).replace('保留原说明', subtitle))
            user = f'修改 app/page.tsx：主标题为“{title}”，标题下说明为“{subtitle}”；保留其余结构和数值。'
        elif family == 3:
            declaration = f'const headingText{n} = "{old}";'
            files['app/page.tsx'] = declaration + '\n' + function.replace(f'<h1>{old}</h1>', f'<h1>{{headingText{n}}}</h1>')
            expected['app/page.tsx'] = files['app/page.tsx'].replace(declaration, declaration.replace(old, title))
            plan.append({'path': 'app/page.tsx', 'kind': 'typescript_symbol', 'symbol': f'headingText{n}', 'replacement': declaration.replace(old, title)})
            user = f'将页面标题改为“{title}”，通过修改 app/page.tsx 中绑定标题的常量完成，不改组件实现及其他内容。'
        elif family == 4:
            addition = f'@media (max-width: 640px) {{ {selector} {{ gap: 6px; }} }}'
            expected['app/globals.css'] = css + addition + '\n'
            plan.append({'path': 'app/globals.css', 'kind': 'css_append', 'replacement': addition})
            user = f'仅在宽度不超过640px时将 {selector} 的 gap 调为6px；在 app/globals.css 追加媒体查询，保留全部现有规则和页面。'
        elif family == 5:
            edit_page(function.replace(old, title))
            edit_css()
            user = f'完成两项修改再提交：app/page.tsx 主标题改为“{title}”；app/globals.css 中 {selector} 原规则 gap 改为{gap}px。其他内容不变，不追加CSS。'
        elif family in [6, 9]:
            component = f'export function {header}() {{ return {heading}; }}\n'
            files['components/statement-heading.tsx'] = component
            files['app/page.tsx'] = f'import {{ {header} }} from "../components/statement-heading";\n' + function.replace(heading, f'<{header} />')
            expected = dict(files)
            expected['components/statement-heading.tsx'] = component.replace(old, title).replace('保留原说明', subtitle)
            plan.append({'path': 'components/statement-heading.tsx', 'kind': 'typescript_symbol', 'symbol': header,
                         'replacement': expected['components/statement-heading.tsx'].strip()})
            if family == 6:
                edit_css()
            else:
                replacement = function.replace(heading, f'<{header} />').replace('冻结合成样本，非真实行情', '已核对冻结来源')
                expected['app/page.tsx'] = files['app/page.tsx'].replace(function.replace(heading, f'<{header} />'), replacement)
                plan.append({'path': 'app/page.tsx', 'kind': 'typescript_symbol', 'symbol': name, 'replacement': replacement.strip()})
            user = f'先查看 app/page.tsx、components/statement-heading.tsx 和 app/globals.css。将标题组件的标题改成“{title}”、说明改成“{subtitle}”；' + (f'将 {selector} 原规则 gap 改为{gap}px。' if family == 6 else '将页面页脚改成“已核对冻结来源”。') + '保留其他结构、声明形式、数值和规则。'
        elif family == 7:
            readonly = True
            files['app/page.tsx'] = function.replace(old, title)
            expected = dict(files)
            user = f'检查 app/page.tsx 主标题是否为“{title}”，若满足则不编辑，读取文件后提交该页面作为候选。'
        elif family == 8:
            typed = function.replace(f'{name}()', f'{name}(): Promise<React.ReactElement>')
            files['app/page.tsx'] = typed
            expected = dict(files)
            edit_page(typed.replace(old, title))
            user = f'将 app/page.tsx 主标题改成“{title}”，保持默认导出、async、返回类型、函数名、数值及其余内容。'
        reads = list(dict.fromkeys([e['path'] for e in plan])) or ['app/page.tsx']
        if family in [6, 9]:
            reads = ['app/page.tsx', 'components/statement-heading.tsx', 'app/globals.css']
        task_split = 'holdout' if split == 'acceptance' else split
        intro = {'train': ['维护已有金融页面：', '请按要求调整报表：', '处理以下页面维护需求：', '请完成本次修改：'],
                 'valid': ['请检查现有文件后落实以下变更：', '核对报表实现并完成这些工作项：'],
                 'acceptance': ['这次需要验收金融报表的局部维护：', '请保持冻结数据，仅落实以下请求：', '请按实际源码完成维护工作：']}[split]
        user = intro[i // 6 % len(intro)] + user
        result.append({'id': f'exec-v3-{split}-audit-{i}' if split != 'acceptance' else f'accept-v4-{i:02d}',
                       'split': task_split, 'family': f'case_{family}', 'variant': i,
                       'user': user + ' 完成后用 submit_result 提交候选。所有数值均为合成冻结数据，不得改写。',
                       'files': files, 'expectedFiles': expected, 'referencePlan': plan,
                       'requiredReads': reads, 'allowReadOnly': readonly,
                       'financial': {'source': 'synthetic-posttraining-v4', 'value': n + .25},
                       'renderedText': [title] if family not in [1, 4] else [old],
                       'annotation': {'source': 'newly authored', 'structure_split': split}, 'fault': None})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for split, count in [('train', 24), ('valid', 12), ('acceptance', 50)]:
        rows = tasks(split, count)
        (args.output / f'{split}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'training-collection.json').write_text(json.dumps(tasks('train', 24) + tasks('valid', 12), ensure_ascii=False, indent=2) + '\n')
    report = {'counts': {'train_tasks': 24, 'validation_tasks': 12, 'acceptance_tasks': 50},
              'sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in args.output.glob('*.json')},
              'scope': 'Synthetic isolated artifact tasks, not production finance research; acceptance never exported as SFT.'}
    (args.output / 'freeze.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

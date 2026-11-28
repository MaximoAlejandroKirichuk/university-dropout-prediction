import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';

const output = process.env.DEMO_DIST ?? 'dist';
const editions = [
  ['index.html', [
    'Con los datos del segundo semestre, la estimación bajó y siguió por debajo del umbral del estudio.',
    'Con los datos del segundo semestre, la estimación subió y se mantuvo en el umbral del estudio o por encima.',
  ], 'Comparamos dos regresiones logísticas', 'Mi aporte:', 'Colab'],
  ['en/index.html', [
    'With second-semester data, the estimate fell and stayed below the study cutoff.',
    'With second-semester data, the estimate rose and stayed at or above the study cutoff.',
  ], 'We compared two logistic regression models', 'My contribution:', 'Colab'],
];

for (const [page, conclusions, team, contribution, notebook] of editions) {
  const html = readFileSync(join(output, page), 'utf8');
  const profiles = [...html.matchAll(/<article class="profile"[\s\S]*?<\/article>/g)].map(([profile]) => profile);

  test(`${page}: each comparison leads with its finding, before the evidence`, () => {
    assert.equal(profiles.length, conclusions.length);
    profiles.forEach((profile, i) => {
      const finding = profile.indexOf(conclusions[i]);
      assert.ok(finding > profile.indexOf('</summary>') && finding < profile.indexOf('<table'));
      assert.equal((profile.match(/<tr class="added"/g) ?? []).length, 2);
    });
  });

  test(`${page}: study and personal contribution have separate attribution`, () => {
    assert.ok(html.includes(team));
    const line = html.match(/<p class="method-contribution">([\s\S]*?)<\/p>/)?.[1];
    assert.ok(line?.includes(contribution) && line.includes(notebook));
  });

  test(`${page}: individual estimates stay out of the profile display`, () => {
    assert.equal(profiles.length, conclusions.length);
    profiles.forEach(profile => assert.doesNotMatch(profile, /\d\s*%/));
  });
}

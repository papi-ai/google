<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

use PapiAI\Google\GeminiModel;

/*
 * Compares the model IDs this package ships against what the provider currently serves.
 *
 * Deliberately dependency-free and run outside the test suite: it talks to the network, so it must
 * never be able to fail CI on a PR. Exits non-zero only when a live model ID has gone or has been
 * given a shutdown date, which is what opens the issue.
 *
 * Constants marked @deprecated are expected to be missing and are reported without failing: we keep
 * them on purpose so callers get a deprecation note rather than an undefined-constant fatal.
 */

require __DIR__ . '/../vendor/autoload.php';

$source = file_get_contents(__DIR__ . '/../src/GoogleProvider.php');

if ($source === false) {
    fwrite(STDERR, "Cannot read the provider source.\n");

    exit(2);
}

/** @var array<string, array{value: string, deprecated: bool, isDefault: bool}> $shipped */
$shipped = [];

// The enum is the source of truth: every ID we ship is a case, and each case knows whether it
// has been retired. No parsing of docblocks, which is what silently skipped four models before.
foreach (GeminiModel::cases() as $model) {
    $shipped[$model->name] = [
        'value' => $model->value,
        'deprecated' => $model->isDeprecated(),
        'isDefault' => false,
    ];
}

// Anything used as a fallback is the dangerous kind: it breaks callers who pass no model at all.
// The provider spells a default as `?? self::CONSTANT`, and each constant aliases an enum case.
preg_match_all('/public const (?P<constant>\w+) = GeminiModel::(?P<case>\w+)->value;/', $source, $aliases, PREG_SET_ORDER);

foreach ($aliases as $alias) {
    if (isset($shipped[$alias['case']]) && preg_match('/\?\?\s*self::' . preg_quote($alias['constant'], '/') . '\b/', $source) === 1) {
        $shipped[$alias['case']]['isDefault'] = true;
    }
}

if ($shipped === []) {
    fwrite(STDERR, "Found no model constants to check, which means the parser needs updating.\n");

    exit(2);
}

// Google's published model lists, in plain text and with no credential. Deliberately not the
// v1beta models endpoint: that needs an API key, and a watchdog on a public repository must not
// require anyone to attach a billable key to it. Video models are published on their own page.
$served = [];

foreach (['https://ai.google.dev/gemini-api/docs/models.md.txt', 'https://aistudio.google.com/docs/video.md'] as $url) {
    $response = @file_get_contents($url);

    if ($response === false) {
        fwrite(STDERR, "Could not reach {$url}. Our connectivity is not evidence of a retirement.\n");

        exit(0);
    }

    preg_match_all('/(?<![0-9a-z.\-])(?:gemini|imagen|veo)-[0-9a-z][0-9a-z.\-]*(?<![.\-])/i', $response, $found);
    $served = array_values(array_unique(array_merge($served, $found[0])));
}

if (count($served) < 5) {
    fwrite(STDERR, "The published lists parsed to almost nothing, which means the page format changed.\n");

    exit(0);
}

$missingLive = [];
$missingDeprecated = [];

foreach ($shipped as $name => $entry) {
    if (in_array($entry['value'], $served, true)) {
        continue;
    }

    $label = sprintf('%s (%s)%s', $name, $entry['value'], $entry['isDefault'] ? ' <- USED AS A DEFAULT' : '');
    $entry['deprecated'] ? $missingDeprecated[] = $label : $missingLive[] = $label;
}

// The published lists cannot show a shutdown on their own: Google goes on naming a retired ID there,
// in the very notice that announces its retirement. Its deprecations page gives each model's
// shutdown date, so a shipped model that has one there and is not marked deprecated is reported too.
$deprecationsUrl = 'https://aistudio.google.com/docs/deprecations.md';
$deprecations = @file_get_contents($deprecationsUrl);

if ($deprecations === false) {
    fwrite(STDERR, "Could not reach {$deprecationsUrl}. Our connectivity is not evidence of a retirement.\n");

    exit(0);
}

// A row of that page is four bullets: the ID, its release date, its shutdown date and what to use instead.
preg_match_all('/^\s*\* `(?P<id>[^`\n]+)`[^\n]*\n\s*\* [^\n]*\n\s*\* (?P<shutdown>[^\n]*)\n\s*\* (?P<instead>[^\n]*)/m', $deprecations, $rows, PREG_SET_ORDER);

if (count($rows) < 5) {
    echo "The deprecations page no longer parses into rows, so a shutdown cannot be seen from here.\n";
    echo "Update the parser in .github/model-watch.php.\n";

    exit(1);
}

/** @var array<string, array{on: int, instead: string}> $shutdowns */
$shutdowns = [];

foreach ($rows as $row) {
    $on = strtotime(trim($row['shutdown']));

    if ($on !== false) {
        $shutdowns[$row['id']] = ['on' => $on, 'instead' => trim($row['instead'])];
    }
}

$shuttingDown = [];

foreach ($shipped as $name => $entry) {
    $shutdown = $shutdowns[$entry['value']] ?? null;

    if ($shutdown === null || $entry['deprecated']) {
        continue;
    }

    $shuttingDown[] = sprintf(
        '%s (%s) %s %s%s. Google names: %s',
        $name,
        $entry['value'],
        $shutdown['on'] < time() ? 'was shut down on' : 'shuts down on',
        date('j F Y', $shutdown['on']),
        $entry['isDefault'] ? ' <- USED AS A DEFAULT' : '',
        $shutdown['instead'],
    );
}

printf(
    "Checked %d shipped model IDs against %d served by the provider and %d shutdown dates.\n\n",
    count($shipped),
    count($served),
    count($shutdowns),
);

if ($missingDeprecated !== []) {
    echo "Already deprecated, so expected to be gone:\n  " . implode("\n  ", $missingDeprecated) . "\n\n";
}

// Reported, but never a failure on its own. We already know about it, and a scheduled job that
// stays red on a known issue becomes wallpaper: the next real failure gets ignored with it.
foreach ($shipped as $name => $entry) {
    if ($entry['deprecated'] && $entry['isDefault']) {
        printf("Note: %s (%s) is deprecated and still used as a default. Known, and tracked separately.\n\n", $name, $entry['value']);
    }
}

if ($missingLive === [] && $shuttingDown === []) {
    echo "Every live model ID still appears in Google's published list, and none has a shutdown date.\n";

    exit(0);
}

// Failing only on the unacknowledged case makes this self-clearing: mark the constant
// @deprecated, and the job goes green again on the next run.
if ($missingLive !== []) {
    echo "NO LONGER PUBLISHED, and not marked deprecated:\n  " . implode("\n  ", $missingLive) . "\n\n";
}

if ($shuttingDown !== []) {
    echo "GIVEN A SHUTDOWN DATE BY GOOGLE, and not marked deprecated:\n  " . implode("\n  ", $shuttingDown) . "\n\n";
}

echo "Mark each one @deprecated with its shutdown date, and repoint anything used as a default.\n";

exit(1);

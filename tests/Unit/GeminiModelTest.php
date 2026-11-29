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

use PapiAI\Core\Effort;
use PapiAI\Google\GeminiModel;
use PapiAI\Google\GoogleProvider;

describe('GeminiModel', function () {
    it('is the source of truth the old constants alias', function () {
        expect(GoogleProvider::MODEL_3_6_FLASH)->toBe(GeminiModel::Flash36->value);
        expect(GoogleProvider::MODEL_4_CARBON)->toBe('gemini-4-carbon');
        expect(GoogleProvider::MODEL_EMBEDDING_2)->toBe('gemini-embedding-2');
        expect(GoogleProvider::IMAGEN_4)->toBe(GeminiModel::Imagen4->value);
        expect(GoogleProvider::MODEL_OMNI_1_2_FLASH)->toBe(GeminiModel::Omni12Flash->value);
        expect(GoogleProvider::MODEL_VEO_3_1)->toBe(GeminiModel::Veo31->value);
    });

    it('returns null for an ID it has not heard of', function () {
        expect(GeminiModel::tryFrom('gemini-4-flash'))->toBeNull();
    });

    it('ships unique IDs', function () {
        $ids = array_map(fn (GeminiModel $m) => $m->value, GeminiModel::cases());

        expect($ids)->toBe(array_unique($ids));
    });

    it('knows the Gemini 4 line and what each takes', function () {
        expect(GeminiModel::from('gemini-4-hydrogen'))->toBe(GeminiModel::Hydrogen4);
        expect(GeminiModel::Hydrogen4->effortLevels())->toBe([Effort::Low, Effort::Medium, Effort::High, Effort::ExtraHigh]);
        expect(GeminiModel::Carbon4->effortLevels())->toBe([Effort::Low, Effort::Medium, Effort::High]);
        expect(GeminiModel::Flash36->effortLevels())->toBe([Effort::Minimal, Effort::Low, Effort::Medium, Effort::High]);
        expect(GeminiModel::Flash38->effortLevels())->toBe([Effort::Low, Effort::Medium, Effort::High]);
    });

    it('knows which models ignore sampling parameters', function () {
        expect(GeminiModel::Flash38->acceptsSampling())->toBeFalse();
        expect(GeminiModel::Argon4->acceptsSampling())->toBeFalse();
        expect(GeminiModel::Flash25->acceptsSampling())->toBeTrue();
    });

    it('knows the one model that is off by default', function () {
        expect(GeminiModel::Flash25Lite->thinksByDefault())->toBeFalse();
        expect(GeminiModel::Flash38->thinksByDefault())->toBeTrue();
    });

    it('knows the dead ones, their dates and their successors', function () {
        expect(GeminiModel::Imagen4->isDeprecated())->toBeTrue();
        expect(GeminiModel::Imagen4->retiredOn())->toBe('2026-08-17');
        expect(GeminiModel::Imagen4->replacement())->toBe(GeminiModel::Flash31Image);
        expect(GeminiModel::Veo2->replacement())->toBe(GeminiModel::Omni12Flash);
        expect(GeminiModel::Veo31->isDeprecated())->toBeTrue();
        expect(GeminiModel::Veo31Lite->retiredOn())->toBe('2026-10-22');
        expect(GeminiModel::Veo31->replacement())->toBe(GeminiModel::Omni12Flash);
        expect(GeminiModel::Omni12Flash->isDeprecated())->toBeFalse();
        expect(GeminiModel::Flash38->isDeprecated())->toBeFalse();
    });

    it('knows the ones Google has given a shutdown date, and what replaces each', function (GeminiModel $model, string $date, GeminiModel $replacement) {
        expect($model->isDeprecated())->toBeTrue();
        expect($model->retiredOn())->toBe($date);
        expect($model->replacement())->toBe($replacement);
        expect($replacement->isDeprecated())->toBeFalse();
    })->with([
        'Gemini 2.0 Flash' => [GeminiModel::Flash20, '2026-06-01', GeminiModel::Flash36],
        'Gemini 2.0 Flash-Lite' => [GeminiModel::Flash20Lite, '2026-06-01', GeminiModel::Flash35Lite],
        'Gemini 2.5 Pro' => [GeminiModel::Pro25, '2026-12-01', GeminiModel::Flash38],
        'Gemini 2.5 Flash' => [GeminiModel::Flash25, '2026-12-01', GeminiModel::Flash35Lite],
        'Gemini 3.1 Flash-Lite' => [GeminiModel::Flash31Lite, '2027-05-07', GeminiModel::Flash35Lite],
        'Gemini 2.5 Flash Image' => [GeminiModel::Flash25Image, '2027-03-15', GeminiModel::Flash31LiteImage],
        'Gemini Embedding 001' => [GeminiModel::Embedding001, '2028-05-14', GeminiModel::Embedding2],
    ]);
});

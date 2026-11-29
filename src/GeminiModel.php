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

namespace PapiAI\Google;

use PapiAI\Core\Effort;

/**
 * Every Google model this package knows, and what each one accepts.
 *
 * The model, not the provider, decides which thinking knob it takes, whether thinking can be
 * switched off and which effort levels exist. Putting that here keeps the provider free of
 * string-sniffing, and lets the model watch enumerate what we ship instead of parsing source.
 *
 * An ID we have not heard of is not an error: `tryFrom()` returns null and the provider reads the
 * generation from the name, assuming newer rather than older.
 *
 * Retirement dates are Google's published shutdown dates, ISO formatted.
 *
 * @see https://ai.google.dev/gemini-api/docs/models
 */
enum GeminiModel: string
{
    case Carbon4 = 'gemini-4-carbon';
    case Argon4 = 'gemini-4-argon';
    case Hydrogen4 = 'gemini-4-hydrogen';
    case Flash38 = 'gemini-3.8-flash';
    /** @deprecated No longer published by Google. Use Flash38. */
    case Flash37 = 'gemini-3.7-flash';
    case Flash36 = 'gemini-3.6-flash';
    /** @deprecated No longer published by Google. Use Flash38. */
    case Flash35 = 'gemini-3.5-flash';
    case Flash35Lite = 'gemini-3.5-flash-lite';
    case Pro31 = 'gemini-3.1-pro-preview';
    /** @deprecated Shutdown date 7 May 2027. Use Flash35Lite. */
    case Flash31Lite = 'gemini-3.1-flash-lite';
    case Flash3 = 'gemini-3-flash-preview';
    /** @deprecated From 1 December 2026 Google answers it with gemini-3.8-flash. Use Flash38. */
    case Pro25 = 'gemini-2.5-pro';
    /** @deprecated From 1 December 2026 Google answers it with gemini-3.5-flash-lite. Use Flash35Lite. */
    case Flash25 = 'gemini-2.5-flash';
    case Flash25Lite = 'gemini-2.5-flash-lite';
    /** @deprecated Shut down 1 June 2026; requests fail. Use Flash36. */
    case Flash20 = 'gemini-2.0-flash';
    /** @deprecated Shut down 1 June 2026; requests fail. Use Flash35Lite. */
    case Flash20Lite = 'gemini-2.0-flash-lite';
    /** @deprecated Shut down 9 March 2026; the alias now redirects to gemini-3.1-pro-preview. */
    case Pro3 = 'gemini-3-pro-preview';
    /** @deprecated Retired; no longer published by Google. */
    case Pro15 = 'gemini-1.5-pro';
    /** @deprecated Retired; no longer published by Google. */
    case Flash15 = 'gemini-1.5-flash';

    case NanoBanana21 = 'gemini-nano-banana-2.1';
    case Flash31Image = 'gemini-3.1-flash-image';
    case Flash31LiteImage = 'gemini-3.1-flash-lite-image';
    case Pro3Image = 'gemini-3-pro-image';
    /** @deprecated Shutdown date 15 March 2027. Use Flash31LiteImage. */
    case Flash25Image = 'gemini-2.5-flash-image';
    case Embedding2 = 'gemini-embedding-2';
    /** @deprecated Shutdown date 14 May 2028. Use Embedding2. */
    case Embedding001 = 'gemini-embedding-001';
    /** @deprecated Imagen shut down 17 August 2026. Use Flash31Image. */
    case Imagen4 = 'imagen-4.0-generate-001';
    /** @deprecated Imagen shut down 17 August 2026. Use Flash31Image. */
    case Imagen4Ultra = 'imagen-4.0-ultra-generate-001';
    /** @deprecated Imagen shut down 17 August 2026. Use Flash31Image. */
    case Imagen4Fast = 'imagen-4.0-fast-generate-001';
    /** @deprecated Imagen 3 is already shut down. Use Flash31Image. */
    case ImagenEdit = 'imagen-3.0-capability-001';

    case Omni12Flash = 'gemini-omni-1.2-flash';
    /** @deprecated Shut down 22 October 2026; requests fail. Use Omni12Flash. */
    case Veo31 = 'veo-3.1-generate-preview';
    /** @deprecated Shut down 22 October 2026; requests fail. Use Omni12Flash. */
    case Veo31Lite = 'veo-3.1-lite-generate-preview';
    /** @deprecated Shut down 30 June 2026; requests fail. Use Omni12Flash. */
    case Veo3 = 'veo-3.0-generate-001';
    /** @deprecated Shut down 30 June 2026; requests fail. Use Omni12Flash. */
    case Veo2 = 'veo-2.0-generate-001';

    /**
     * The thinking levels this model accepts on the Interactions API, in the neutral vocabulary.
     *
     * Every text model takes a level there, the 2.5 generation included. Empty for the image,
     * video and retired models.
     *
     * @return list<Effort>
     */
    public function effortLevels(): array
    {
        return match ($this) {
            self::Hydrogen4 => [Effort::Low, Effort::Medium, Effort::High, Effort::ExtraHigh],
            self::Carbon4, self::Argon4, self::Flash38, self::Pro31,
            self::Pro25, self::Flash25, self::Flash25Lite => [Effort::Low, Effort::Medium, Effort::High],
            self::Pro3 => [Effort::Low, Effort::High],
            self::Flash37, self::Flash36, self::Flash35, self::Flash35Lite, self::Flash31Lite,
            self::Flash3 => [Effort::Minimal, Effort::Low, Effort::Medium, Effort::High],
            default => [],
        };
    }

    /**
     * Whether thinking is off unless a level is sent. Only 2.5 Flash-Lite, where "none" means
     * sending nothing.
     */
    public function thinksByDefault(): bool
    {
        return $this !== self::Flash25Lite;
    }

    /**
     * Whether `temperature` is honoured. Gemini 3.6 and later, Gemini 4 included, ignore it and
     * return a deprecation header, so sending it is refused before the request.
     */
    public function acceptsSampling(): bool
    {
        return match ($this) {
            self::Carbon4, self::Argon4, self::Hydrogen4, self::Flash38, self::Flash37, self::Flash36 => false,
            default => true,
        };
    }

    /**
     * Whether Google has retired this model, or has published the date on which it will.
     */
    public function isDeprecated(): bool
    {
        return match ($this) {
            self::Pro3, self::Pro15, self::Flash15, self::Flash35, self::Flash37,
            self::Flash20, self::Flash20Lite, self::Pro25, self::Flash25, self::Flash31Lite,
            self::Flash25Image, self::Embedding001,
            self::Imagen4, self::Imagen4Ultra, self::Imagen4Fast, self::ImagenEdit,
            self::Veo31, self::Veo31Lite, self::Veo3, self::Veo2 => true,
            default => false,
        };
    }

    /**
     * The published shutdown date, ISO formatted, where Google gave one.
     */
    public function retiredOn(): ?string
    {
        return match ($this) {
            self::Pro3 => '2026-03-09',
            self::Flash20, self::Flash20Lite => '2026-06-01',
            self::Pro25, self::Flash25 => '2026-12-01',
            self::Flash25Image => '2027-03-15',
            self::Flash31Lite => '2027-05-07',
            self::Embedding001 => '2028-05-14',
            self::Imagen4, self::Imagen4Ultra, self::Imagen4Fast => '2026-08-17',
            self::Veo3, self::Veo2 => '2026-06-30',
            self::Veo31, self::Veo31Lite => '2026-10-22',
            default => null,
        };
    }

    /**
     * What to use instead, for the retired models that have a successor here.
     */
    public function replacement(): ?self
    {
        return match ($this) {
            self::Pro3 => self::Pro31,
            self::Flash20 => self::Flash36,
            self::Pro25 => self::Flash38,
            self::Flash20Lite, self::Flash25, self::Flash31Lite => self::Flash35Lite,
            self::Flash25Image => self::Flash31LiteImage,
            self::Embedding001 => self::Embedding2,
            self::Imagen4, self::Imagen4Ultra, self::Imagen4Fast, self::ImagenEdit => self::Flash31Image,
            self::Veo31, self::Veo31Lite, self::Veo3, self::Veo2 => self::Omni12Flash,
            default => null,
        };
    }
}

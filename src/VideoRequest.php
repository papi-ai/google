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

use PapiAI\Core\Exception\ProviderException;

/**
 * A request for a video, as the Interactions API takes it.
 *
 * The video runs as a background interaction, so creating it returns at once and the result is
 * read later by its id. Options with no counterpart on Gemini Omni are refused rather than dropped.
 *
 * @see https://ai.google.dev/gemini-api/docs/omni
 *
 * @internal
 */
final class VideoRequest
{
    private const PROVIDER = 'google';
    private const FRAMES_PER_SECOND = 24;

    /**
     * @param array<array-key, mixed> $options The caller's options, as VideoProviderInterface documents them
     */
    public function __construct(
        private readonly string $model,
        private readonly string $prompt,
        private readonly array $options,
    ) {
    }

    /**
     * @return array<string, mixed>
     *
     * @throws ProviderException When an option cannot be honoured
     */
    public function toPayload(): array
    {
        $this->refuseWhatCannotBeHonoured();

        return [
            'model' => $this->model,
            'input' => $this->input(),
            'background' => true,
            'response_format' => $this->format(),
        ];
    }

    private function refuseWhatCannotBeHonoured(): void
    {
        if (isset($this->options['negativePrompt'])) {
            throw new ProviderException('Gemini Omni takes no "negativePrompt". Say what to leave out in the prompt itself.', self::PROVIDER);
        }

        if (isset($this->options['fps']) && (int) $this->options['fps'] !== self::FRAMES_PER_SECOND) {
            throw new ProviderException(
                sprintf('Gemini Omni films at %d frames per second, so "fps" of %d cannot be honoured.', self::FRAMES_PER_SECOND, (int) $this->options['fps']),
                self::PROVIDER,
            );
        }
    }

    /**
     * The prompt alone, or an image ahead of the prompt that says what to do with it.
     *
     * @return string|list<array<string, string>>
     */
    private function input(): string|array
    {
        if (!isset($this->options['image'])) {
            return $this->prompt;
        }

        return [
            [
                'type' => 'image',
                'data' => (string) $this->options['image'],
                'mime_type' => (string) ($this->options['imageMimeType'] ?? 'image/png'),
            ],
            ['type' => 'text', 'text' => $this->prompt],
        ];
    }

    /**
     * @return array<string, string>
     */
    private function format(): array
    {
        $format = ['type' => 'video'];

        if (isset($this->options['aspectRatio'])) {
            $format['aspect_ratio'] = (string) $this->options['aspectRatio'];
        }

        if (isset($this->options['durationSeconds'])) {
            $format['duration'] = $this->options['durationSeconds'] . 's';
        }

        if (isset($this->options['resolution'])) {
            $format['resolution'] = (string) $this->options['resolution'];
        }

        return $format;
    }
}

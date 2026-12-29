from configparser import ConfigParser

import numpy
import pygame
import pytest

from _asteroid import Asteroid
from _bullet import Bullet
from _game import Game
from _hud import HorizontalGlyphCounter, TextCounter
from _ship import Ship
from asteroidsgame import AsteroidsGame, PROJECT_DIR


@pytest.fixture(scope='module', autouse=True)
def pygame_session():
    pygame.init()
    yield
    pygame.quit()


@pytest.fixture(autouse=True)
def repeatable_spawns(monkeypatch):
    monkeypatch.setattr('_asteroid.rng', numpy.random.default_rng(0))


@pytest.mark.parametrize(
    'config', [None, ConfigParser()], ids=['none', 'empty'])
def test_built_in_defaults(config):
    app = AsteroidsGame(config)
    game = app._game
    assert app._window_size == AsteroidsGame.default_window_size
    assert app._frame_rate == AsteroidsGame.default_frame_rate
    assert game._lives.count == Game.default_initial_lives - 1
    assert game._lives._scale == HorizontalGlyphCounter.default_scale
    assert game._score._font_height == TextCounter.default_font_height
    assert len(game._asteroids) == Game.default_asteroids_count
    assert game._asteroids[0]._area_ratio == Asteroid.default_area_ratio
    assert game._ship._reload_period == Ship.default_reload_period
    _, bullet = game._ship.fire_bullet()
    assert bullet._lifespan == Bullet.default_lifespan
    if config is not None:
        assert config.sections() == []


def test_bundled_config():
    config = ConfigParser()
    config.read(PROJECT_DIR / 'config.ini')
    app = AsteroidsGame(config)
    assert app._window_size == (1000, 562)
    assert app._game._initial_lives == 3
    assert app._game._score._font_height == 32
    _, bullet = app._game._ship.fire_bullet()
    assert bullet._lifespan == config.getfloat('BULLET', 'lifespan')


def test_game_only_override_reaches_nested_game():
    config = ConfigParser()
    config.read_string('[GAME]\ninitial lives = 5')
    app = AsteroidsGame(config)
    assert app._window_size == AsteroidsGame.default_window_size
    assert app._game._lives.count == 4
    assert app._game._respawn_period == Game.default_respawn_period
    assert config.sections() == ['GAME']
    assert dict(config['GAME']) == {'initial lives': '5'}


def test_partial_display_and_hud():
    config = ConfigParser()
    config.read_dict({
        'DISPLAY': {'width': '1024', 'foreground color': 'red'},
        'GAME': {'asteroids count': '0'},
        'HUD': {'glyph scale': '0.5'},
    })
    app = AsteroidsGame(config)
    assert app._window_size == (1024, AsteroidsGame.default_window_size[1])
    assert app._background_color == AsteroidsGame.default_background_color
    assert app._game._ship._color == 'red'
    assert app._game._asteroids == []
    assert app._game._score._font_height == TextCounter.default_font_height
    assert app._game._lives._scale == 0.5


def test_font_only_override_uses_glyph_class_default(monkeypatch):
    monkeypatch.setattr(HorizontalGlyphCounter, 'default_scale', 0.75)
    config = ConfigParser()
    config.read_string('[HUD]\nfont height = 24')
    game = Game(AsteroidsGame.default_window_size, 'white', config)
    assert game._score._font_height == 24
    assert game._lives._scale == 0.75


def test_ship_passes_partial_config_to_bullets():
    config = ConfigParser()
    config.read_dict({
        'SHIP': {'reload period': '0'},
        'BULLET': {'lifespan': '0.25'},
    })
    ship = Ship((0, 0), (0, 0), (1, 0), 0, 'white', config)
    assert ship.prototype.get_size() == (
        Ship.default_length, Ship.default_width)
    _, bullet = ship.fire_bullet()
    assert ship._reloading == 0
    assert bullet._muzzle_speed == Bullet.default_muzzle_speed
    bullet.tick(0.25)
    assert not bullet.is_alive()


def test_partial_asteroid_distributions_and_constructor():
    config = ConfigParser()
    # Equal minimum and median make each distribution deterministic.
    config.read_dict({'ASTEROID': {
        'minimum diameter': Asteroid.default_median_diameter,
        'median speed': '0',
    }})
    diameter = Asteroid.generate_diameter(config)
    velocity = Asteroid.generate_velocity(config)
    assert diameter == Asteroid.default_median_diameter
    assert numpy.linalg.norm(velocity) == 0
    asteroid = Asteroid(diameter, (0, 0), velocity, 'white', config)
    assert asteroid._minimum_diameter == diameter
    assert asteroid._energy_ratio == Asteroid.default_energy_ratio


@pytest.mark.parametrize('section, option, value', [
    ('DISPLAY', 'width', ''),
    ('GAME', 'initial lives', '2.5'),
    ('SHIP', 'reload period', 'slow'),
    ('BULLET', 'lifespan', 'forever'),
    ('ASTEROID', 'median speed', 'fast'),
    ('HUD', 'glyph scale', 'large'),
])
def test_invalid_values_still_raise(section, option, value):
    config = ConfigParser()
    config.read_dict({section: {option: value}})
    with pytest.raises(ValueError):
        app = AsteroidsGame(config)
        app._game._ship.fire_bullet()


def test_blank_color_is_not_replaced_by_default():
    config = ConfigParser()
    config.read_string('[DISPLAY]\nbackground color =')
    with pytest.raises(KeyError) as error:
        AsteroidsGame(config)
    assert error.value.args == ('',)
